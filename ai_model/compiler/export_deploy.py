"""Firmware-ready ONNX + camera-domain calibration set for Acuity (hm_d_nw_2nd slot, V2.7 decoder).

Graph: S5M2XShuffleYOLOX with to_firmware() folded in (reg bias[0:2] += grid_off from the checkpoint contract,
obj bias += obj shift, sigmoid on obj/body/head) -> output [1,1680,7] = dx, dy, tw, th, obj, body, head (probabilities).
Input [1,3,256,320] RGB in [0,1]; Acuity's NV12 preproc node takes the camera's uint8 Y/UV (input meta scale 1/255).
Checks the folded graph against fw_sim.Firmware.export(raw, c) (same transform fw_sim scored).
Fold-shuffle (default; --no-fold-shuffle reproduces the pre-fold packages byte for byte): the channel shuffle of the last
ShuffleUnit of stage2/3/4 is dropped and its permutation folded into the consumers' input channels (exact). Without it
Acuity emits a DDR-to-DDR TP TensorTranspose pair after stage2 (40x32x116 > 128 KiB VIP SRAM): V2.2a arch-model cycles
9.03M -> 5.01M (stock 2nd slot 5.85M), .nb -30 KB, pool -9 KB.

Calibration: N images, top-left letterboxed like the camera, drawn from val (CrowdHuman), UFDD, DarkFace and HardNeg;
half get the training camera aug (defocus / highlight / motion / ISO / V-Log), all are NV12-roundtripped. Written as
lossless PNG + dataset.txt (Acuity TEXT database). ref_inputs.npy / ref_outputs.npy: the first 8, for comparing
pegasus inference (float / quantized) against PyTorch.

Usage (flat next to train_v2.py / camera_aug.py / model_v2.py / fw_sim.py):
  python export_deploy.py --ckpt final_v2_1_ep100_ema.pt --obj-shift -3.712 --out-dir deploy_v21 [--key model] [--calib 256] [--cle] [--no-fold-shuffle]
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)  # deployed flat next to its siblings
sys.path += [os.path.join(os.path.dirname(_here), d) for d in ("models", "datasets", "train", "audit")]  # repo layout
import train_v2 as T  # noqa: E402
from camera_aug import GpuCameraAug  # noqa: E402
from fw_sim import Firmware  # noqa: E402
from model_v2 import S5M2XShuffleYOLOX, equalize_cross_layer, fold_bn, to_firmware  # noqa: E402

CALIB_SETS = [("val_v2_cached.jsonl", None, 0.40), ("ufdd_v2_cached.jsonl", None, 0.25),
              ("{extra}", "darkface_val", 0.20), ("{extra}", "hardneg_val", 0.15)]  # jsonl, source filter, share


@torch.no_grad()
def fold_last_shuffles(m):
    """In place, exact: drop the channel shuffle of the last ShuffleUnit of stage2/3/4 and fold its permutation
    (shuffled[k] = plain[perm[k]]) into the consumers' input channels: lateral 1x1, and the next stage's first unit
    (branch1 dw + its BN (if not folded) + pw inputs, branch2 pw inputs). Per-tensor UINT8 is permutation invariant."""
    def no_shuffle(u):
        def fwd(x):
            if u.stride == 1:
                x1, x2 = torch.split(x, [u.branch_c, u.branch_c], dim=1)
                return torch.cat([x1, u.branch2(x2)], dim=1)
            return torch.cat([u.branch1(x), u.branch2(x)], dim=1)
        u.forward = fwd

    def perm_in(conv, inv):
        conv.weight.copy_(conv.weight[:, inv].clone())

    c4_consumer = (
        m.sppf.cv1
        if (getattr(m, "use_sppf", False) and getattr(m, "sppf_pos", "c4") == "c4" and hasattr(m, "sppf"))
        else m.lat4
    )
    for stage, nxt, lat in ((m.stage2, m.stage3, m.lat2), (m.stage3, m.stage4, m.lat3), (m.stage4, None, c4_consumer)):
        u, c = stage[-1], stage[-1].oup
        inv = torch.argsort(torch.tensor([(k % 2) * (c // 2) + k // 2 for k in range(c)]))
        no_shuffle(u)
        perm_in(lat.conv, inv)
        if nxt is not None:
            b1 = nxt[0].branch1
            for t in [b1[0].weight, b1[0].bias] + ([b1[1].weight, b1[1].bias, b1[1].running_mean, b1[1].running_var]
                                                  if isinstance(b1[1], torch.nn.BatchNorm2d) else []):
                if t is not None:
                    t.copy_(t[inv].clone())
            perm_in(b1[2], inv)
            perm_in(nxt[0].branch2[0], inv)


def calib_batch(a, n):
    rng = np.random.default_rng(0)
    out = []
    for f, src, share in CALIB_SETS:
        ds = T.S5M2XDatasetV2(os.path.join(a.data_dir, f.format(extra=a.extra_jsonl)), is_train=False, eval_align="topleft")
        idx = [i for i, r in enumerate(ds.recs) if src is None or r["source"] == src]
        for i in rng.choice(idx, size=int(round(n * share)), replace=False):
            s = ds[int(i)]
            out.append((s[0], s[6], s[7]))
    out = out[:n]
    imgs = T.to_gpu_img(torch.stack([o[0] for o in out]), "cpu")
    valid, disp = T.split_aux(torch.stack([o[1] for o in out]), "cpu")
    has_depth = torch.tensor([float(o[2]) for o in out])
    aug = GpuCameraAug(torch.device("cpu"))
    torch.manual_seed(0)
    with torch.no_grad():
        x_aug = torch.cat([aug(imgs[i:i + 16], valid[i:i + 16], disp[i:i + 16], has_depth[i:i + 16], p_defocus=0.55, p_global=0.25,
                               p_boost=0.6, p_motion=0.20, p_iso=0.45, p_vlog=0.25)[0] for i in range(0, len(out), 16)])
        x_plain = GpuCameraAug.nv12_subsample(imgs)
    pick = (torch.arange(len(out)) % 2 == 0).view(-1, 1, 1, 1)
    return torch.where(pick, x_aug, x_plain).clamp(0, 1)


def load_stride_calib(path, default_pivot=-1.7346010553881064):
    """Load per-stride obj calibration JSON:
    {"pivot": -1.7346..., "strides": {"8": {"alpha": 1.5, "dc": 0.0}, "16": {...}, "32": {...}}, "cls_bias": [0.0, 0.0]}.
    """
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    pivot = float(cfg.get("pivot", default_pivot))
    st_cfg = cfg.get("strides", cfg)
    out = {}
    for s in (8, 16, 32):
        entry = st_cfg.get(str(s), st_cfg.get(f"head{s}", {}))
        alpha = float(entry.get("alpha", 1.0))
        dc = float(entry.get("dc", 0.0))
        if not (0.8 <= alpha <= 2.2):
            raise ValueError(f"stride {s} alpha={alpha} outside quantization-safe range [0.8, 2.2]")
        out[s] = (alpha, dc)
    cb = cfg.get("cls_bias")
    cls_bias = (float(cb[0]), float(cb[1])) if cb is not None else None
    return pivot, out, cls_bias


def parse_cls_bias(spec):
    if not spec:
        return None
    parts = [float(x.strip()) for x in str(spec).split(",") if x.strip()]
    if len(parts) != 2:
        raise ValueError(f"--cls-bias expects 'd_body,d_head', got {spec!r}")
    return (parts[0], parts[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--key", default="model")
    ap.add_argument("--obj-shift", type=float, required=True, help="c* from fw_sim.py for this checkpoint")
    ap.add_argument("--obj-scale", type=float, default=1.0, help="obj-logit temperature scale around --obj-pivot")
    ap.add_argument("--obj-pivot", type=float, default=-1.7346010553881064, help="pivot used by --obj-scale")
    ap.add_argument("--stride-calib", default="", help="JSON with per-stride head8/16/32 (alpha, dc) around pivot")
    ap.add_argument("--cls-bias", "--cls-shift", dest="cls_bias", default="", help="optional 'd_body,d_head' class-logit shifts")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data-dir", default=os.path.expanduser("~/lumix-acuity/datasets/unified"))
    ap.add_argument("--extra-jsonl", default="eval_extra_v2_2_cached.jsonl")
    ap.add_argument("--calib", type=int, default=256)
    ap.add_argument("--cle", action="store_true", help="fold BN + cross-layer equalization before export (per-tensor UINT8 "
                    "weights: V2.2a has depthwise convs whose per-channel ranges span 150x)")
    ap.add_argument("--no-fold-shuffle", dest="fold_shuffle", action="store_false", help="keep the last channel shuffle of "
                    "stage2/3/4 (pre-fold graph; slower on the NPU: DDR-to-DDR TP transposes)")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out_dir, "calib"), exist_ok=True)

    stride_pivot = a.obj_pivot
    stride_map = {s: (a.obj_scale, 0.0) for s in (8, 16, 32)}
    cls_bias = (0.0, 0.0)
    if a.stride_calib:
        stride_pivot, stride_map, cfg_cb = load_stride_calib(a.stride_calib, default_pivot=a.obj_pivot)
        if cfg_cb is not None:
            cls_bias = cfg_cb
        if a.obj_scale != 1.0:
            raise SystemExit("Pass either --obj-scale or --stride-calib, not both")
    elif not (0.8 <= a.obj_scale <= 2.2):
        raise SystemExit(f"--obj-scale={a.obj_scale} outside quantization-safe range [0.8, 2.2]")
    cli_cb = parse_cls_bias(a.cls_bias)
    if cli_cb is not None:
        cls_bias = cli_cb

    ck = T.load_resume_checkpoint(a.ckpt, "cpu")
    contract = ck.get("contract", T.LEGACY)
    m = S5M2XShuffleYOLOX(num_classes=2, **ck.get("arch", {}))  # V2.7 presets (stock / c96 / depths) from the ckpt
    m.load_state_dict(ck[a.key])
    m.eval()

    x = calib_batch(a, a.calib)
    with torch.no_grad():
        raw = m(x)
        if a.cle:
            fold_bn(m)
            pairs = equalize_cross_layer(m)
            e = float((m(x) - raw).abs().max())
            print(f"CLE over {len(pairs)} conv pairs: max abs diff vs original {e:.2e}", flush=True)
            assert e < 1e-3, e
        if a.fold_shuffle and getattr(m, "backbone", "shuffle") == "shuffle":
            y0 = m(x)
            fold_last_shuffles(m)
            e = float((m(x) - y0).abs().max())
            print(f"fold-shuffle (stage2/3/4 last unit): max abs diff vs unfolded {e:.2e}", flush=True)
            assert e < 1e-4, e
        has_affine = any(alpha_s != 1.0 or dc_s != 0.0 for alpha_s, dc_s in stride_map.values())
        if has_affine:
            for s, h in ((8, m.head8), (16, m.head16), (32, m.head32)):
                alpha_s, dc_s = stride_map[s]
                b_add = (1.0 - alpha_s) * stride_pivot + dc_s + a.obj_shift
                h.obj_pred.weight.mul_(alpha_s)
                h.obj_pred.bias.mul_(alpha_s).add_(b_add)
            to_firmware(m, float(contract["grid_off"]), 0.0, cls_shift=cls_bias)
        else:
            to_firmware(m, float(contract["grid_off"]), a.obj_shift, cls_shift=cls_bias)
        y = m(x)
    gx, gy, _, _, st = T.build_anchors(torch.device("cpu"))
    raw_ref = raw.clone()
    for sl, s in ((slice(0, 1280), 8), (slice(1280, 1600), 16), (slice(1600, 1680), 32)):
        alpha_s, dc_s = stride_map[s]
        if alpha_s != 1.0 or dc_s != 0.0:
            raw_ref[..., sl, 4] = alpha_s * (raw_ref[..., sl, 4] - stride_pivot) + stride_pivot + dc_s
    ref = Firmware(gx, gy, st, grid_add=float(contract["grid_off"])).export(raw_ref, a.obj_shift)
    if cls_bias[0] != 0.0:
        ref[..., 5] = torch.sigmoid(raw_ref[..., 5] + cls_bias[0])
    if cls_bias[1] != 0.0:
        ref[..., 6] = torch.sigmoid(raw_ref[..., 6] + cls_bias[1])
    err = float((y - ref).abs().max())
    print(f"contract {contract} | obj shift {a.obj_shift} | stride_map {stride_map} | cls_bias {cls_bias} | "
          f"folded graph vs fw_sim export: max abs diff {err:.2e}", flush=True)
    assert err < (1e-3 if a.cle else 1e-4), err
    print("output range per channel min/max:", [(round(float(y[..., c].min()), 3), round(float(y[..., c].max()), 3)) for c in range(7)])

    onnx_path = os.path.join(a.out_dir, "deploy.onnx")
    torch.onnx.export(m, x[:1], onnx_path, input_names=["input"], output_names=["uid_1_out_0"],
                      opset_version=11, do_constant_folding=True, dynamo=False)
    lines = []
    for i in range(len(x)):
        p = os.path.abspath(os.path.join(a.out_dir, "calib", f"calib_{i:04d}.png"))
        rgb = (x[i].permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        if not cv2.imwrite(p, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise RuntimeError(f"cv2.imwrite failed for calibration image: {p}")
        lines.append(p)
    open(os.path.join(a.out_dir, "dataset.txt"), "w").write("\n".join(lines) + "\n")
    # reference pairs from the PNG-quantized inputs (what Acuity will read)
    xr = torch.stack([torch.from_numpy(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)).permute(2, 0, 1) for p in lines[:8]]).float() / 255.0
    with torch.no_grad():
        np.save(os.path.join(a.out_dir, "ref_inputs.npy"), xr.numpy())
        np.save(os.path.join(a.out_dir, "ref_outputs.npy"), m(xr).numpy())
    json.dump({"ckpt": os.path.abspath(a.ckpt), "key": a.key, "contract": contract, "obj_shift": a.obj_shift,
               "obj_scale": a.obj_scale, "obj_pivot": stride_pivot, "stride_calib": {str(k): {"alpha": v[0], "dc": v[1]} for k, v in stride_map.items()},
               "cls_bias": list(cls_bias), "cle": a.cle, "fold_shuffle": a.fold_shuffle, "arch": ck.get("arch", {}),
               "calib": len(lines), "fold_max_abs_diff": err, "fw_sim_cross_check_max_abs_diff": err}, open(os.path.join(a.out_dir, "export_meta.json"), "w"), indent=1)
    print(f"wrote {onnx_path} ({os.path.getsize(onnx_path):,} B), {len(lines)} calibration PNGs, dataset.txt, ref_*.npy", flush=True)


if __name__ == "__main__":
    main()
