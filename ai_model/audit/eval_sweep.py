"""Offline eval of a detector checkpoint: operating-point sweep + face-GT protocol check + per-channel output range.

- Threshold sweep: HardNeg FP/img and recall/precision per set for thr 0.20..0.95; picks the lowest thr with FP/img <= 0.10.
- Face sets (UFDD / DarkFace): training expands face GT to a head box (w x1.28, h x1.33, train_v2.py) but the in-training
  eval matches predictions against the raw face box at IoU 0.5 (perfect head box vs face box IoU = 0.587). Reported here
  under both GT protocols (face / head-expanded) and IoU 0.3, plus the pred/GT size ratio of matched detections.
- OutRange per channel vs the stock per-tensor UINT8 output range [-2.84, +2.95].

- --arch v1: V1 baseline (train_v1_baseline.S5M2XHumanNet, FCOS ltrb + body/head/face, no obj) mapped exactly into the V2
  [B,1680,7] logit layout; the head slot takes V1's head channel on CrowdHuman and its face channel on UFDD / DarkFace /
  HardNeg. --stretch: plain resize to 320x256 (V1's train/eval geometry) instead of V2's centre letterbox.

- --arch rtdetrv4: external teacher candidate (e.g. Awiros/person_and_head_detection RT-DETRv4-S, CrowdHuman visible body
  + head, Apache-2.0) via the official RT-DETRv4 repo (--rt-repo). It sees exactly the student's 320x256 letterboxed
  (NV12-subsampled) eval input, bottom-padded to 320x320 and resized to --rt-size; boxes come back in 320x256 coords,
  then score >= 0.05 and per-class NMS 0.5 like the student. A lower bound for the teacher (it never sees > 320 px).
  --rt-hires: the teacher gets a 2x letterbox (640x512 from the 480 px cache) instead; GT, content rect and output boxes
  stay in 320x256 coords, so the protocol is unchanged. Synthetic bokeh sets are skipped (the renderer is 320x256).

Usage (code deployed flat next to train_v2.py):
  python eval_sweep.py --ckpt best_v2.pt [--key model] [--data-dir ~/lumix-acuity/datasets/unified] [--arch v2|v1] [--stretch]
  python eval_sweep.py --arch rtdetrv4 --ckpt best_stg2.safetensors --rt-repo RT-DETRv4 [--rt-size 640]
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)  # deployed flat next to its siblings
sys.path += [os.path.join(os.path.dirname(_here), d) for d in ("models", "datasets", "train", "audit")]  # repo layout
import train_v2 as T  # noqa: E402
from camera_aug import GpuCameraAug  # noqa: E402

THRS = np.round(np.arange(0.10, 0.951, 0.05), 2)  # 0.15 = firmware threshold (after the export obj shift)
FACE_SRC = ("ufdd_focus", "ufdd_motion", "ufdd_illumination", "darkface_val")


face_to_head = T.face_to_head_gt  # same expansion as training (face -> approximate head), letterboxed coords


def iou_mat(a, b):
    ix1, iy1 = torch.maximum(a[:, None, 0], b[None, :, 0]), torch.maximum(a[:, None, 1], b[None, :, 1])
    ix2, iy2 = torch.minimum(a[:, None, 2], b[None, :, 2]), torch.minimum(a[:, None, 3], b[None, :, 3])
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    aa = ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None]
    ab = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None, :]
    return inter / (aa + ab - inter + 1e-6)


def greedy(det, gt, iou_thr):
    """Score-ordered greedy matching (same as eval_suite). Returns tp flags per det and matched gt index (-1)."""
    tp = np.zeros(len(det), dtype=bool)
    mj = np.full(len(det), -1)
    if len(det) == 0 or len(gt) == 0:
        return tp, mj
    ious = iou_mat(det[:, :4], gt[:, :4]).cpu().numpy()
    used = np.zeros(len(gt), dtype=bool)
    for i in range(len(det)):
        row = np.where(used, 0.0, ious[i])
        j = int(row.argmax())
        if row[j] >= iou_thr:
            tp[i], mj[i], used[j] = True, j, True
    return tp, mj


def ap101(scores, tp, n_gt):
    if n_gt == 0 or len(scores) == 0:
        return 0.0
    o = np.argsort(-scores)
    tc, fc = np.cumsum(tp[o]), np.cumsum(~tp[o])
    rec, prec = tc / n_gt, tc / np.maximum(tc + fc, 1e-8)
    return float(np.mean([prec[rec >= r].max() if (rec >= r).any() else 0.0 for r in np.linspace(0, 1, 101)]))


class Collector:
    """Per (set name): list of (dets [K,5] score-sorted, gt [G,5], image content rect) for one class."""

    def __init__(self):
        self.items = {}

    def add(self, name, det, gt, rect):
        self.items.setdefault(name, []).append((det, gt, rect))


@torch.no_grad()
def collect(model_fn, loaders, aug, ax, ay, st, dev, skip_bokeh=False):
    col = Collector()
    n_hn, hn = 0, []
    out_lo, out_hi, vmin, vmax, n_el = torch.zeros(7), torch.zeros(7), torch.full((7,), 1e9), torch.full((7,), -1e9), 0
    specs = [  # (set, loader key, source, cls, min_size, bokeh)
        ("FG-Body", "val", "crowdhuman_val", 0, 16, "none"),
        ("FG-Head", "val", "crowdhuman_val", 1, 12, "none"),
        ("DepthBGFocus", "val", "crowdhuman_val", 1, 16, "depth_bg"),
        ("UFDD-Focus", "ufdd", "ufdd_focus", 1, 12, "none"),
        ("UFDD-Motion", "ufdd", "ufdd_motion", 1, 12, "none"),
        ("UFDD-Dark", "ufdd", "ufdd_illumination", 1, 12, "none"),
        ("DarkFace", "extra", "darkface_val", 1, 12, "none"),
    ]
    for lk in ("val", "ufdd", "extra"):
        for bokeh in ("none", "depth_bg"):
            todo = [s for s in specs if s[1] == lk and s[5] == bokeh and not (skip_bokeh and bokeh != "none")]
            if not todo and not (lk == "extra" and bokeh == "none"):
                continue
            torch.manual_seed(0)
            for imgs, boxes_list, _, _, _, srcs, aux, has_depth in loaders[lk]:
                imgs = T.to_gpu_img(imgs, dev)
                if bokeh == "none":
                    x = aug.nv12_subsample(imgs)
                else:
                    valid, disp = T.split_aux(aux, dev)
                    x, _ = aug.apply_eval_depth_bgfocus(imgs, valid, disp, has_depth.to(dev))
                p = model_fn(x, lk)
                if torch.is_tensor(p):  # [B,1680,7] head output -> student decode; else per-image {cls: dets}
                    p = p.float()
                    dets = lambda b, c, p=p: T.decode_and_nms(p[b], ax, ay, st, c, score_thr=0.05, iou_thr=0.50)
                else:
                    dets = lambda b, c, p=p: p[b][c]
                if torch.is_tensor(p) and lk == "val" and bokeh == "none":
                    pc = p.reshape(-1, 7).cpu()
                    out_lo += (pc < -2.84).sum(0)
                    out_hi += (pc > 2.95).sum(0)
                    vmin, vmax = torch.minimum(vmin, pc.min(0).values), torch.maximum(vmax, pc.max(0).values)
                    n_el += pc.shape[0]
                for b in range(len(srcs)):
                    if lk == "extra" and bokeh == "none" and srcs[b] == "hardneg_val":
                        n_hn += 1
                        for c in (0, 1):
                            hn.extend(dets(b, c)[:, 4].tolist())
                        continue
                    for name, _, src, cls, ms, _ in todo:
                        if srcs[b] != src:
                            continue
                        gt = boxes_list[b].to(dev)
                        gt = gt[gt[:, 4].long() == cls]
                        if len(gt):
                            gt = gt[torch.maximum(gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1]) >= ms]
                        if len(gt) == 0:
                            continue
                        det = dets(b, cls)
                        if len(det):
                            det = det[torch.maximum(det[:, 2] - det[:, 0], det[:, 3] - det[:, 1]) >= ms * 0.75]
                        col.add(name, det, gt, T.content_rect(aux[b, 0]))
    rng = {f"ch{c}": {"min": round(float(vmin[c]), 2), "max": round(float(vmax[c]), 2),
                      "below_-2.84": round(float(out_lo[c]) / max(n_el, 1), 4), "above_2.95": round(float(out_hi[c]) / max(n_el, 1), 4)}
           for c in range(7)} if n_el else {}
    return col, np.array(hn), n_hn, rng


def metrics(col, hn_scores, n_hn):
    res = {"hardneg_fp_per_img": {f"{t:.2f}": round(float((hn_scores >= t).sum()) / max(n_hn, 1), 3) for t in THRS}}
    ok = [t for t in THRS if (hn_scores >= t).sum() / max(n_hn, 1) <= 0.10]
    t_star = float(ok[0]) if ok else None
    res["thr_at_fp<=0.10"] = t_star
    # exact operating point: threshold at which HardNeg FP/img == 0.10 (k-th highest FP score), for fair cross-model recall
    k = int(0.10 * n_hn)
    hs = np.sort(hn_scores)[::-1]
    t_ex = float(hs[k]) + 1e-6 if len(hs) > k else 0.05
    res["thr_exact_fp0.10"] = round(t_ex, 4)
    res["n_hardneg"] = n_hn
    for name, items in col.items.items():
        variants = [("face_iou0.5", False, 0.5), ("face_iou0.3", False, 0.3), ("head_iou0.5", True, 0.5)] \
            if name.startswith(("UFDD", "DarkFace")) else [("iou0.5", False, 0.5)]
        res[name] = {}
        for vn, expand, it in variants:
            sc, tp, n_gt, ratios = [], [], 0, []
            for det, gt, rect in items:
                g = face_to_head(gt, rect) if expand else gt
                t_, mj = greedy(det, g, it)
                sc.append(det[:, 4].cpu().numpy())
                tp.append(t_)
                n_gt += len(g)
                if vn == "face_iou0.3":
                    for i in np.where(t_)[0]:
                        d, gg = det[i], g[mj[i]]
                        ratios.append(float(((d[2] - d[0]) * (d[3] - d[1]) / ((gg[2] - gg[0]) * (gg[3] - gg[1]))).sqrt()))
            sc, tp = np.concatenate(sc) if sc else np.zeros(0), np.concatenate(tp) if tp else np.zeros(0, bool)
            r = {"AP": round(ap101(sc, tp, n_gt), 3), "n_gt": n_gt}
            for t in THRS:
                m = sc >= t
                r[f"R@{t:.2f}"] = round(float(tp[m].sum()) / max(n_gt, 1), 3)
                r[f"P@{t:.2f}"] = round(float(tp[m].sum()) / max(int(m.sum()), 1), 3)
            m = sc >= t_ex
            r["R@fp0.10"] = round(float(tp[m].sum()) / max(n_gt, 1), 3)
            r["P@fp0.10"] = round(float(tp[m].sum()) / max(int(m.sum()), 1), 3)
            if ratios:
                r["pred/gt_side_ratio_median"] = round(float(np.median(ratios)), 3)
            res[name][vn] = r
    return res


def build_rtdetrv4(ckpt, repo, dev):
    """Official RT-DETRv4 model + postprocessor for a 2-class (0 person/body, 1 head) release checkpoint.
    post(model(x [B,3,S,S] in [0,1]), orig_sizes [B,2] = (w, h)) -> labels, boxes (xyxy in orig_sizes), scores."""
    import types
    from safetensors.torch import load_file
    for name, attrs in (("torch.utils.tensorboard", {"SummaryWriter": object}), ("calflops", {"calculate_flops": None})):
        try:
            __import__(name)
        except Exception:  # import-time only deps of the training engine
            sys.modules[name] = types.SimpleNamespace(**attrs)
    sys.path.insert(0, os.path.abspath(repo))
    from engine.core import YAMLConfig
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(ckpt)), "rtdetrv4_person_head_inference.yml")
    base = os.path.abspath(os.path.join(repo, "configs", "rtv4", "rtv4_hgnetv2_s_coco.yml"))
    sd = load_file(ckpt)
    tdim = int(sd["encoder.feature_projector.0.weight"].shape[0]) if "encoder.feature_projector.0.weight" in sd else 1152
    open(cfg_path, "w").write(f"__include__: ['{base}']\nnum_classes: 2\nremap_mscoco_category: False\n"
                              f"HGNetv2:\n  pretrained: False\nHybridEncoder:\n  distill_teacher_dim: {tdim}\n")
    cfg = YAMLConfig(cfg_path)
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    cfg.model.load_state_dict(sd)
    model, post = cfg.model.deploy().to(dev).eval(), cfg.postprocessor.deploy()
    for mod in model.modules():  # HybridEncoder keeps its eval pos_embed{i} as plain attributes, not buffers
        for k, v in list(vars(mod).items()):
            if k.startswith("pos_embed") and torch.is_tensor(v):
                setattr(mod, k, v.to(dev))
    return model, post, tdim


def load_rtdetrv4(args, dev):
    """-> fn(x [B,3,256,320] in [0,1], lk) returning per image {cls: det [K,5] score-sorted} (0 body, 1 head)."""
    import torchvision
    model, post, tdim = build_rtdetrv4(args.ckpt, args.rt_repo, dev)
    S = args.rt_size

    @torch.no_grad()
    def fn(x, lk):
        out = []
        pad = x.shape[-1] - x.shape[-2]  # bottom-pad to square: 320x320 canvas (or 640x640 with --rt-hires)
        for i in range(0, x.shape[0], 8):  # small chunks: shares the GPU with a training run
            xb = F.pad(x[i:i + 8].float(), (0, 0, 0, pad))
            if xb.shape[-1] != S:
                xb = F.interpolate(xb, size=(S, S), mode="bilinear", align_corners=False)
            labels, boxes, scores = post(model(xb), torch.tensor([[320, 320]] * xb.shape[0], device=dev))
            for b in range(xb.shape[0]):
                d = {}
                for c in (0, 1):
                    m = (labels[b] == c) & (scores[b] >= 0.05)
                    bx, sc = boxes[b][m].float(), scores[b][m].float()
                    bx[:, [0, 2]] = bx[:, [0, 2]].clamp(0, 320)
                    bx[:, [1, 3]] = bx[:, [1, 3]].clamp(0, 256)
                    k = torchvision.ops.nms(bx, sc, 0.5)  # sorted by score
                    d[c] = torch.cat([bx[k], sc[k, None]], 1)
                out.append(d)
        return out
    return fn, {"epoch": None, "score": None, "teacher_dim": tdim, "rt_size": S}


def load_model(args, dev):
    if args.arch == "rtdetrv4":
        return load_rtdetrv4(args, dev)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if args.arch == "v2":
        from model_v2 import S5M2XShuffleYOLOX
        m = S5M2XShuffleYOLOX(num_classes=2, **ck.get("arch", {}))  # V2.5 wide teachers save {"width", "fp"}
        m.load_state_dict(ck[args.key])
        m = m.to(dev).eval()
        contract = ck.get("contract", T.LEGACY)  # V2.3 checkpoints decode (g + dx) * stride
        T.set_contract(contract)
        return (lambda x, lk: m(x)), {"epoch": ck.get("epoch"), "score": ck.get("score"), "contract": contract}
    if args.arch == "v1":
        from train_v1_baseline import S5M2XHumanNet
        m = S5M2XHumanNet(num_classes=3, width=1.0)
        m.load_state_dict(ck[args.key])
        m = m.to(dev).eval()

        def v1_as_v2(x, lk):
            o = m(x).float()                                   # [B,1680,7] = l,t,r,b,body,head,face (raw logits)
            L, Tp, R, Bt = F.relu(o[..., :4]).unbind(-1)
            reg = torch.stack([(R - L) / 2, (Bt - Tp) / 2, torch.log(L + R), torch.log(Tp + Bt)], -1)
            obj = torch.full_like(L, 30.0)                     # sigmoid(30) == 1 -> score = sigmoid(cls)
            head = o[..., 5] if lk == "val" else o[..., 6]     # CrowdHuman head | face for UFDD / DarkFace / HardNeg
            return torch.cat([reg, obj[..., None], o[..., 4:5], head[..., None]], -1)
        return v1_as_v2, {"epoch": ck.get("epoch"), "score": ck.get("score")}
    raise NotImplementedError(f"arch {args.arch}")


def letterbox_2x(img, boxes, align_mode="center"):
    """Teacher hi-res eval: same geometry as train_v2.letterbox_320x256 (boxes / rect in 320x256 coords), image on a
    2x canvas (640x512) resized straight from the source. Drop-in for train_v2.letterbox_320x256."""
    _, b, (px, py, nw, nh) = _LETTERBOX(img, boxes, align_mode)
    big = np.zeros((512, 640) + img.shape[2:], dtype=np.uint8)
    h, w = img.shape[:2]
    big[2 * py:2 * py + 2 * nh, 2 * px:2 * px + 2 * nw] = cv2.resize(
        img, (2 * nw, 2 * nh), interpolation=cv2.INTER_AREA if 2 * nw < w else cv2.INTER_LINEAR)
    return big, b, (px, py, nw, nh)


_LETTERBOX = T.letterbox_320x256


def stretch_320x256(img, boxes, align_mode="center"):
    """V1 geometry: plain resize to 320x256 (no letterbox). Drop-in for train_v2.letterbox_320x256."""
    h, w = img.shape[:2]
    out = cv2.resize(img, (320, 256), interpolation=cv2.INTER_AREA if (w > 320 or h > 256) else cv2.INTER_LINEAR)
    b = boxes.copy()
    if len(b):
        b[:, [0, 2]] *= 320.0 / max(w, 1)
        b[:, [1, 3]] *= 256.0 / max(h, 1)
    return out, b, (0, 0, 320, 256)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--key", default="model", help="best_v2.pt: 'model' (EMA); last.pt: 'ema'")
    ap.add_argument("--arch", default="v2", help="v2 | v1 | rtdetrv4")
    ap.add_argument("--rt-repo", default="RT-DETRv4", help="--arch rtdetrv4: official RT-DETRv4 repo path")
    ap.add_argument("--rt-size", type=int, default=640, help="--arch rtdetrv4: square input size")
    ap.add_argument("--rt-hires", action="store_true", help="--arch rtdetrv4: 2x letterbox input (640x512), no bokeh sets")
    ap.add_argument("--data-dir", default=os.path.expanduser("~/lumix-acuity/datasets/unified"))
    ap.add_argument("--out", default="")
    ap.add_argument("--stretch", action="store_true", help="plain resize instead of letterbox (V1 geometry)")
    ap.add_argument("--extra-jsonl", default="eval_extra_v2_cached.jsonl", help="V2.2: eval_extra_v2_2_cached.jsonl")
    ap.add_argument("--align", default="", help="eval letterbox placement center|topleft (default: the checkpoint's "
                    "contract, i.e. topleft for V2.3, centre otherwise); compare models under the same placement")
    ap.add_argument("--hn-exclude", default="", help="audit_label_people json: drop hardneg_val images with a person >= --hn-exclude-thr")
    ap.add_argument("--hn-exclude-thr", type=float, default=0.5)
    args = ap.parse_args()
    dev = torch.device("cuda")
    if args.stretch:
        T.letterbox_320x256 = stretch_320x256  # patched before the DataLoader workers fork
    if args.rt_hires:
        assert args.arch == "rtdetrv4", "--rt-hires is for the external teacher only"
        T.letterbox_320x256 = letterbox_2x
    model, meta = load_model(args, dev)
    align = args.align or meta.get("contract", T.LEGACY)["eval_align"]
    meta["align"] = align
    mk = lambda f, **kw: torch.utils.data.DataLoader(T.S5M2XDatasetV2(os.path.join(args.data_dir, f), is_train=False,
                                                                      eval_align=align, **kw),
                                                     batch_size=64, shuffle=False, num_workers=6, collate_fn=T.collate_fn)
    loaders = {"val": mk("val_v2_cached.jsonl", max_items=1500, with_depth=not args.rt_hires),
               "ufdd": mk("ufdd_v2_cached.jsonl", with_depth=False), "extra": mk(args.extra_jsonl, with_depth=False)}
    if args.hn_exclude:
        fl = json.load(open(args.hn_exclude)).get("hardneg_val", {}).get("flagged", [])
        bad = {x["img"] for x in fl if x["max_person"] >= args.hn_exclude_thr}
        ds = loaders["extra"].dataset
        n0 = len(ds.recs)
        ds.recs = [r for r in ds.recs if not (r["source"] == "hardneg_val" and r["img"] in bad)]
        print(f"hn-exclude: dropped {n0 - len(ds.recs)} hardneg_val images with a person >= {args.hn_exclude_thr}")
    _, _, ax, ay, st = T.build_anchors(dev)
    col, hn, n_hn, rng = collect(model, loaders, GpuCameraAug(dev), ax, ay, st, dev, skip_bokeh=args.rt_hires)
    res = {"ckpt": args.ckpt, **meta, "out_range": rng, **metrics(col, hn, n_hn)}
    out = args.out or os.path.splitext(args.ckpt)[0] + "_sweep.json"
    json.dump(res, open(out, "w"), indent=1)

    # compact summary
    t = res["thr_at_fp<=0.10"]
    print(f"ckpt={args.ckpt} arch={args.arch} stretch={args.stretch} align={meta.get('align')} epoch={meta['epoch']} | HardNeg FP/img: " +
          " ".join(f"{k}:{v}" for k, v in res["hardneg_fp_per_img"].items() if float(k) in (0.35, 0.5, 0.6, 0.7, 0.8, 0.9)))
    print(f"HardNeg n={res['n_hardneg']} | lowest grid thr with FP/img<=0.10: {t} | exact thr at FP/img=0.10: {res['thr_exact_fp0.10']}")
    for name in ("FG-Body", "FG-Head", "DepthBGFocus", "UFDD-Focus", "UFDD-Motion", "UFDD-Dark", "DarkFace"):
        for vn, r in res.get(name, {}).items():
            at = f" R@fp0.10={r['R@fp0.10']} P@fp0.10={r['P@fp0.10']}"
            ratio = f" side_ratio={r['pred/gt_side_ratio_median']}" if "pred/gt_side_ratio_median" in r else ""
            print(f"  {name:13s} {vn:12s} AP={r['AP']:.3f} R@0.35={r['R@0.35']} P@0.35={r['P@0.35']}{at}{ratio} (n_gt={r['n_gt']})")
    lim = "all channels" if T.HINGE_ALL else "dx,dy,tw,th only; obj/body/head are logits, sigmoid is folded in at export"
    print(f"OutRange per channel [dx,dy,tw,th,obj,body,head] vs [-2.84, 2.95] (must hold: {lim}):")
    for c, v in rng.items():
        print(f"  {c}: min={v['min']} max={v['max']} below={v['below_-2.84']:.2%} above={v['above_2.95']:.2%}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
