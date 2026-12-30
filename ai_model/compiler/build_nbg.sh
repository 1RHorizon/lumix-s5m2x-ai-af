#!/bin/bash
# Deploy dir (from export_deploy.py: deploy.onnx, dataset.txt, ref_inputs/outputs.npy) -> 2-input NV12 NBG for the
# hm_d_nw_2nd slot, checked by verify_vpmn.py (slot <= 1,441,792 B; pool.size soft limit 677,376 B; op table).
# PRIMARY: <name>_timvx_0x10014.nb - same version / feat_db / op structure as the stock slot (SH=3: NV12 preproc and
#   2 nearest resizes). dump_nv12_10014.c must RunGraph once: the simulator driver writes SH ops into the NBG only on
#   execution, VerifyGraph alone leaves them as empty entries (every bridge .nb before 12-10 had that defect).
# FALLBACK: <name>_acuity_0x1000e.nb - Acuity's own pack (also SH complete; ~46 KB larger), published if it passes validation.
#   The V2.7 loader only checks magic, hw_target 0x84 and version <= 0x10014 (HANDOVER 3.9).
#   Acuity 5.21.1: import onnx -> inputmeta (NV12 preproc node, RGB order, scale 1/255) -> uint8 asymmetric_affine PTQ over
#   every calibration image -> export ovxlib (VIPNANODI_PID0X84) -> link the generated vnn_*.c against TIM-VX v1.1.50
#   (dump_nv12_10014.c) -> VerifyGraph with VIV_VX_ENABLE_SAVE_NETWORK_BINARY writes network_binary.nb (0x10014).
# Also prints the Acuity quantized-vs-PyTorch output drift on the 8 reference images.
# The Acuity environment's Python needs PyYAML or ruamel.yaml for the quantization gate.
# Usage: LUMIX_ROOT=/path/to/acuity-env build_nbg.sh <deploy_dir> [name]
set -euo pipefail
D=$(cd "$1" && pwd); NAME=${2:-$(basename "$D")}
L=${LUMIX_ROOT:-$HOME/lumix-acuity}; HERE=$(cd "$(dirname "$0")" && pwd)
VERIFY=$HERE/verify_vpmn.py
if [ ! -f "$VERIFY" ]; then VERIFY=$HERE/../../tools/verify_vpmn.py; fi
if [ ! -f "$VERIFY" ]; then echo "verify_vpmn.py not found beside build_nbg.sh or in the repository tools directory" >&2; exit 1; fi
A=$L/acuity5211; P=$A/pegasus; TV=$L/timvx/TIM-VX; VC=$L/vcmdtools_10014; PY=$L/.venv/bin/python
cd "$D"
N=$(grep -c . dataset.txt)
(
  export LD_LIBRARY_PATH=$A/acuitylib
  $P import onnx --model deploy.onnx --output-model deploy.json --output-data deploy.data > import.log 2>&1
  $P generate inputmeta --model deploy.json --input-meta-output deploy_meta.yml > meta.log 2>&1
  # pegasus inference vs PyTorch: RGB order (reverse_channel false) and scale 1/255 reproduce the float graph exactly
  sed -e "s#reverse_channel: true#reverse_channel: false#" -e "s#scale: 1.0#scale: 0.00392156862745098#" \
      -e "s#add_preproc_node: false#add_preproc_node: true#" -e "s#preproc_type: IMAGE_RGB#preproc_type: IMAGE_NV12#" deploy_meta.yml > meta_nv12.yml
  for pat in "reverse_channel: false" "scale: 0.00392156862745098" "add_preproc_node: true" "preproc_type: IMAGE_NV12"; do
    grep -Fq "$pat" meta_nv12.yml || { echo "ERROR: sed failed to apply '$pat' in meta_nv12.yml" >&2; exit 1; }
  done
  head -8 dataset.txt > dataset_ref.txt
  sed -e "s#path: dataset.txt#path: dataset_ref.txt#" meta_nv12.yml > meta_nv12_ref.yml
  grep -Fq "path: dataset_ref.txt" meta_nv12_ref.yml || { echo "ERROR: sed failed to set dataset_ref.txt in meta_nv12_ref.yml" >&2; exit 1; }
  # --iterations: the default (1) calibrates on a single image
  $P quantize --model deploy.json --model-data deploy.data --with-input-meta meta_nv12.yml --quantizer asymmetric_affine \
      --qtype uint8 --algorithm normal --rebuild --iterations "$N" > quant.log 2>&1
  "$PY" - <<'PY'
import json

try:
    from yaml import safe_load
except ImportError:
    try:
        from ruamel.yaml import YAML
    except ImportError:
        raise SystemExit("ERROR: quantization validation requires PyYAML or ruamel.yaml")
    safe_load = YAML(typ="safe").load

with open("deploy.json", encoding="utf-8") as f:
    layers = json.load(f)["Layers"]
with open("deploy.quantize", encoding="utf-8") as f:
    params = safe_load(f)
params = params.get("quantize_parameters") if isinstance(params, dict) else None
if not isinstance(params, dict):
    raise SystemExit("ERROR: deploy.quantize is missing the quantize_parameters mapping")

sigmoids = {name: layer for name, layer in layers.items() if layer["op"].lower() == "sigmoid"}
if len(sigmoids) < 6:
    raise SystemExit(f"ERROR: expected >= 6 Sigmoid layers in deploy.json, got {len(sigmoids)}")

# Check the input tensor, since Sigmoid outputs can legitimately have zero_point=0.
for name, layer in sigmoids.items():
    inputs = layer.get("inputs")
    if not isinstance(inputs, list) or len(inputs) != 1 or not isinstance(inputs[0], str):
        raise SystemExit(f"ERROR: Sigmoid {name} must have one tensor input")
    tensor = inputs[0]
    entry = params.get(tensor)
    if not isinstance(entry, dict) or "zero_point" not in entry:
        raise SystemExit(f"ERROR: missing zero_point for Sigmoid {name} input {tensor} in deploy.quantize")
    zp = entry["zero_point"]
    if isinstance(zp, list) and len(zp) == 1:
        zp = zp[0]
    if type(zp) is not int or not 0 < zp < 255:
        raise SystemExit(f"ERROR: invalid zero_point {zp!r} for Sigmoid {name} input {tensor} in deploy.quantize")
print(f"Sigmoid input zero_point gate: PASS ({len(sigmoids)} layers)")
PY
  rm -rf inf_q
  $P inference --model deploy.json --model-data deploy.data --model-quantize deploy.quantize --dtype quantized \
      --with-input-meta meta_nv12_ref.yml --iterations 8 --output-dir inf_q > inf_q.log 2>&1
  rm -rf exp exp_nbg_unify
  # output prefix v2 -> vnn_CreateV2, as dump_nv12_10014.c expects
  $P export ovxlib --model deploy.json --model-data deploy.data --model-quantize deploy.quantize --with-input-meta meta_nv12.yml \
      --dtype quantized --optimize VIPNANODI_PID0X84 --viv-sdk $A/vcmdtools --pack-nbg-unify --output-path exp/v2 > export.log 2>&1
)
sed -n '/Error(/p' import.log quant.log export.log | sed 's/\x1b\[[0-9;]*m//g'
cp "$HERE/dump_nv12_10014.c" exp/
gcc -O1 -o exp/dump_nv12_10014 exp/dump_nv12_10014.c exp/vnn_v2.c exp/vnn_pre_process.c exp/vnn_post_process.c -Iexp \
    -I$TV/src/tim/vx/internal/include -I$TV/prebuilt-sdk/x86_64_linux/include -I$VC/include/ovxlib \
    -L$TV/build/src/tim -ltim-vx $VC/lib/libjpeg.a -lm -Wl,-rpath,$TV/build/src/tim:$TV/prebuilt-sdk/x86_64_linux/lib \
    2> exp/gcc.log || { grep -E "error" exp/gcc.log; exit 1; }
rm -rf nb && mkdir nb
(
  cd nb
  export VIVANTE_SDK_DIR=$TV/prebuilt-sdk/x86_64_linux LD_LIBRARY_PATH=$TV/prebuilt-sdk/x86_64_linux/lib:$TV/build/src/tim
  export VSIMULATOR_CONFIG=VIPNANODI_PID0X84 VIV_VX_ENABLE_SAVE_NETWORK_BINARY=1 VSI_USE_IMAGE_PROCESS=1
  ../exp/dump_nv12_10014 ../exp/v2.export.data > dump.log 2>&1
)
# Hard gates BEFORE promoting .nb artifacts to final release filenames
SIG_CNT=$(grep -o '"SIGMOID"' nb/graph.json | wc -l | tr -d ' ')
echo "SIGMOID ops in graph: $SIG_CNT"
if [ "$SIG_CNT" -lt 6 ]; then
  echo "ERROR: expected >= 6 SIGMOID ops in nb/graph.json (obj+cls across 3 scales), got $SIG_CNT" >&2
  exit 1
fi
"$PY" "$VERIFY" --human-slot nb/network_binary.nb
cp nb/network_binary.nb "${NAME}_timvx_0x10014.nb"
fallback="${NAME}_acuity_0x1000e.nb"
if "$PY" "$VERIFY" --human-slot exp_nbg_unify/network_binary.nb; then
  cp exp_nbg_unify/network_binary.nb "$fallback"
else
  rm -f -- "$fallback"
  echo "WARNING: Acuity fallback failed validation and was skipped: $fallback" >&2
fi
$PY - <<'PY'
import glob, numpy as np
ro = np.load("ref_outputs.npy")
yq = np.stack([np.loadtxt(sorted(glob.glob(f"inf_q/iter_{i}_attach_*_1680_7.tensor"))[0]).reshape(1680, 7) for i in range(len(ro))])
d = np.abs(yq - ro)
sc, sq = ro[..., 4:5] * ro[..., 5:7], yq[..., 4:5] * yq[..., 5:7]
print("Acuity uint8 vs PyTorch (8 ref images) |diff| mean per ch [dx,dy,tw,th,obj,body,head]:", np.round(d.mean((0, 1)), 4).tolist())
print(f"  p99 {np.round(np.percentile(d, 99, axis=(0, 1)), 3).tolist()} | score obj*cls mean |diff| where float > 0.10: "
      f"{np.abs(sq - sc)[sc > 0.10].mean():.4f} | anchors > 0.15 float {(sc > 0.15).sum()} / uint8 {(sq > 0.15).sum()}")
PY
