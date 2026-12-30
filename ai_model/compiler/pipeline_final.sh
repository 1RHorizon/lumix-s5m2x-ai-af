#!/bin/bash
# Reproducible deploy pipeline for LUMIX hm_d_nw_2nd (TIM-VX 0x00010014 NV12 NBG).
#
# Usage:
#   [CLE=0] [FOLD_SHUFFLE=0] [OBJ_SCALE=2.0] [OBJ_PIVOT=-1.7346] [CALIB=256] \
#   [EXPECTED_SHA256=<sha256>] [SKIP_EVAL=0] \
#   bash pipeline_final.sh <name> <ckpt> <key> <obj_shift>
#
# Exact v1.4.0 release reproduction command (run in $LUMIX_ROOT/deploy with local training checkpoint & Acuity SDK):
#   v1.4.0 V2.17 Tight-Torso Sharp15 (alpha=1.50, zero 3018-tuning leakage):
#     CLE=0 FOLD_SHUFFLE=0 OBJ_SCALE=1.50 OBJ_PIVOT=-1.7346010553881064 CALIB=256 SKIP_EVAL=1 \
#     EXPECTED_SHA256=5ae86f262c2c42e4349ba7d9b3fda187bbf1769130f3665e3bc50f2ba6cf4a9b \
#     bash pipeline_final.sh v217_stock_torso_sharp15_normal \
#       <path/to/FinalStockTorso_last.pt> ema -2.580975
#
# Historical v1.3.0 release reproduction commands:
#   #1 v1.3.0 SHARP20 fp008:
#     CLE=0 FOLD_SHUFFLE=0 OBJ_SCALE=2.0 OBJ_PIVOT=-1.7346 CALIB=256 SKIP_EVAL=1 \
#     EXPECTED_SHA256=3a1b254190ff7e88507e6c903e2a0ebf4f4b868d8088b78f5c39f232e164f90f \
#     bash pipeline_final.sh v216_rot14_sharp20_normal_fp008 \
#       <path/to/s5m2x_v2_16_stock_rot14_fwqat/last.pt> ema -4.06
#
#   #2 v1.3.0 SHARP20 fp003 (low-FP):
#     CLE=0 FOLD_SHUFFLE=0 OBJ_SCALE=2.0 OBJ_PIVOT=-1.7346 CALIB=256 SKIP_EVAL=1 \
#     EXPECTED_SHA256=e653304269b3516c19a6070da4e18179a24c47f47c9b827a321494b617880506 \
#     bash pipeline_final.sh v216_rot14_sharp20_normal_fp003 \
#       <path/to/s5m2x_v2_16_stock_rot14_fwqat/last.pt> ema -5.79
#
# Notes:
# - Default flags match v1.4.0 release metadata: cle=false, fold_shuffle=false,
#   obj_scale=1.50, obj_pivot=-1.7346010553881064, calib=256 (stratified rounding yields 255 PNGs),
#   and build_nbg.sh (--algorithm normal, TIM-VX v1.1.50 0x00010014).
# - Needs $LUMIX_ROOT/deploy/ containing flat deploy scripts + eval_in (from fw_sim.py --dump-inputs).

set -euo pipefail

if [ $# -lt 4 ]; then
  echo "Usage: bash $0 <name> <ckpt> <key> <obj_shift>" >&2
  exit 2
fi

NAME=$1; CK=$2; KEY=$3; C=$4
L=${LUMIX_ROOT:-$HOME/lumix-acuity}
PY=${PY:-$L/.venv/bin/python}
CLE=${CLE:-0}
FOLD_SHUFFLE=${FOLD_SHUFFLE:-0}
OBJ_SCALE=${OBJ_SCALE:-1.50}
OBJ_PIVOT=${OBJ_PIVOT:--1.7346010553881064}
CALIB=${CALIB:-256}
EXPECTED_SHA256=${EXPECTED_SHA256:-}
SKIP_EVAL=${SKIP_EVAL:-0}

cd "$L/deploy"
if [[ ! "$NAME" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ ]]; then
  echo "Invalid build name: $NAME" >&2
  exit 2
fi
if [[ -e "$NAME.pipeline.log" || -L "$NAME.pipeline.log" ]] || ! mkdir -- "$NAME"; then
  echo "Choose a fresh build name. Cannot reserve output directory and log: $NAME" >&2
  exit 1
fi
set -C
exec > "$NAME.pipeline.log" 2>&1
set +C

echo "== config: name=$NAME ckpt=$CK key=$KEY obj_shift=$C obj_scale=$OBJ_SCALE obj_pivot=$OBJ_PIVOT cle=$CLE fold_shuffle=$FOLD_SHUFFLE calib=$CALIB"

NB="$NAME/${NAME}_timvx_0x10014.nb"
EXPORT_ARGS=(
  --ckpt "$CK"
  --key "$KEY"
  --obj-shift "$C"
  --obj-scale "$OBJ_SCALE"
  --obj-pivot "$OBJ_PIVOT"
  --calib "$CALIB"
  --out-dir "$NAME"
)
[ "$CLE" = "1" ] && EXPORT_ARGS+=(--cle)
[ "$FOLD_SHUFFLE" = "0" ] && EXPORT_ARGS+=(--no-fold-shuffle)

echo "== export $(date +%T): $PY -u export_deploy.py ${EXPORT_ARGS[*]}"
"$PY" -u export_deploy.py "${EXPORT_ARGS[@]}"
echo "== build $(date +%T): bash build_nbg.sh $NAME $NAME"
bash build_nbg.sh "$NAME" "$NAME"

ACTUAL_SHA256=$(sha256sum "$NB" | awk '{print $1}')
echo "== sha256: $ACTUAL_SHA256  $NB"
if [ -n "$EXPECTED_SHA256" ]; then
  if [ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]; then
    echo "ERROR: SHA-256 mismatch! expected=$EXPECTED_SHA256 actual=$ACTUAL_SHA256" >&2
    exit 1
  fi
  echo "== sha256 check: PASS"
fi

if [ "$SKIP_EVAL" != "1" ]; then
  if [ ! -f "int8_eval.sh" ]; then
    echo "ERROR: int8_eval.sh not found in $PWD (pass SKIP_EVAL=1 to build & SHA-verify .nb without batch INT8 eval)" >&2
    exit 1
  fi
  echo "== int8 $(date +%T)"
  RESUME=0 bash int8_eval.sh "$NAME" v21/eval_in 250 > "$NAME/int8_eval.log" 2>&1 || { tail -5 "$NAME/int8_eval.log"; exit 1; }
  echo "== fw_sim $(date +%T)"
  "$PY" -u fw_sim.py --ckpt "$CK" --key "$KEY" --device cuda --fp-extra 0.05,0.2 \
    --int8-dir "$NAME/inf_eval" --int8-c "$C" --obj-scale "$OBJ_SCALE" --obj-pivot "$OBJ_PIVOT" \
    --out "$NAME/fw_sim_int8.json" > "$NAME/fw_sim_int8.log" 2>&1
  grep -E "recalibration|variant|deploy\)|INT8|C at|@HardNeg" "$NAME/fw_sim_int8.log" || true
fi

echo "FINAL_DONE $(date +%T)"
