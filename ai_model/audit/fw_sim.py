"""Firmware-path simulation: what a V2.x checkpoint delivers on the S5M2X through the V2.7 decoder
(docs/NPU-DECODE-CONTRACT.md), incl. the shared per-tensor UINT8 output.

Export transform on the raw head [B,1680,7] (no retraining): ch0/1 += grid_off from the checkpoint contract (training
decodes (g+grid_off+dx)*s, firmware (g+dx)*s: legacy V2.1/V2.2 +0.5, V2.3 --fw-contract +0); ch4 = sigmoid(obj + c) (c = export-time obj bias shift, calibrated so HardNeg FP/img ~ 0.10 at the firmware's
fixed 0.15); ch5/6 = sigmoid(cls). One asymmetric UINT8 scale/zp for all 7 channels from min/max over a calibration
subset. Firmware decode: skip anchor if q_obj == zp; score = obj*cls > 0.15 with per-anchor class argmax; cx = (gx+dx)*s,
w = exp(tw)*s, (int) truncation, clamp to the content [0,clip_w-1]x[0,clip_h-1]; per-class greedy NMS IoU > 0.30 on
inclusive integer areas; top-10 per class. Topleft letterbox (camera). Sets / GT protocol as eval_sweep.py (face sets
on head-expanded GT clipped to the content rect; detections < 0.75 x min_size dropped for P/R only).

Inputs are rounded to 8 bit (camera NV12 / Acuity PNG). Acuity INT8 full-eval: --dump-inputs DIR writes every eval input
as PNG + dataset.txt (fixed order); run `pegasus inference --dtype quantized` over it with the built deploy.quantize, then
--int8-dir <inference out> --int8-c <export obj shift> adds "E Acuity INT8" next to "C" at the same c.

Body "found" rule (2026-12-14 Gate 2): every set also reports found_R / found_P (IoU >= 0.5 or >= 60 % of the detection inside
the GT; the stock body class is a torso box) and score_med (median score of the found positives). Matched-FP tiers: every run
scores the deploy path at HardNeg FP/img 0.004 and 0.03 as well (rows "C @HardNeg FP <t>", c calibrated on HardNeg and
reported with 3 decimals). --from-raw npz re-scores a saved raw file without inference (only sets the npz lacks are run, e.g.
--exlpose-dir). --exlpose-dir adds the ExLPose real-camera low-light body sets (LL-N / LL-H / LL-E, A7M3, Ricoh GR3);
--exlpose-gain 35 adds a copy of them on digitally gained input ("@g35": the cached frames have a mean luma of 0.1-8 / 255).
V2.4 (optional, off by default -> output unchanged): --coco-jsonl eval_coco_v2_4_cached.jsonl adds COCO-Body / COCO-Head
(val2017 people; head boxes derived from keypoints, build_v2_4_jsonl.py) and HN-COCO (val2017 without people, teacher
filtered), plus "C2": the obj shift calibrated to FP/img 0.10 on HardNeg + HN-COCO pooled. --save-raw out.npz stores
the collected raw head outputs + GT so other scripts can re-score without images:
    from fw_sim import Sim
    sim = Sim.from_npz("raw_v22a.npz")            # or Sim(raw, imgs_meta, contract, sets)
    c = sim.calibrate(0.10)                         # original HardNeg; sim.calibrate(0.10, sim.hn_idx + sim.hncoco_idx) = C2
    r = sim.run(c, True)                            # same dict as the "C calibrated quant (deploy)" row
    r = sim.run(c, False, y=my_exported_y)          # any [N,1680,7] camera-output tensor (e.g. a modified export)

Usage (flat next to train_v2.py / camera_aug.py / model_v2.py):
  python fw_sim.py --ckpt final_v2_1_ep100_ema.pt [--key model] [--extra-jsonl eval_extra_v2_2_cached.jsonl]
  python fw_sim.py --ckpt ... --int8-dir deploy_v21/inf_eval --int8-c -3.712
  python fw_sim.py --ckpt ... --coco-jsonl eval_coco_v2_4_cached.jsonl --save-raw raw.npz
"""
import argparse
import glob
import json
import os
import sys
import tempfile

import cv2
import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)  # deployed flat next to its siblings
sys.path += [os.path.join(os.path.dirname(_here), d) for d in ("models", "datasets", "train", "audit")]  # repo layout
import train_v2 as T  # noqa: E402
from camera_aug import GpuCameraAug  # noqa: E402
from model_v2 import S5M2XShuffleYOLOX  # noqa: E402

STOCK = (0.022709, 125)
SETS = [  # name, loader, source, cls, min_size, face->head
    ("FG-Body", "val", "crowdhuman_val", 0, 16, False), ("FG-Head", "val", "crowdhuman_val", 1, 12, False),
    ("UFDD-Focus", "ufdd", "ufdd_focus", 1, 12, True), ("UFDD-Motion", "ufdd", "ufdd_motion", 1, 12, True),
    ("UFDD-Dark", "ufdd", "ufdd_illumination", 1, 12, True), ("DarkFace", "extra", "darkface_val", 1, 12, True)]
COCO_SETS = [("COCO-Body", "coco", "coco_val_person", 0, 16, False), ("COCO-Head", "coco", "coco_val_person", 1, 12, False)]
HN_SRC, HNCOCO_SRC = "hardneg_val", "hardneg_coco_val"
EXLPOSE_SETS = [  # real-camera low light (datasets/build_exlpose.py): test split by the well-lit twin's gain (N < 15 <= H < 24 <= E), other cameras
    ("ExLPose-LL-N", "exlpose_test", "exlpose_test_LL-N", 0, 16, False), ("ExLPose-LL-H", "exlpose_test", "exlpose_test_LL-H", 0, 16, False),
    ("ExLPose-LL-E", "exlpose_test", "exlpose_test_LL-E", 0, 16, False), ("ExLPose-A7M3", "exlpose_ocn", "exlpose_ocn_A7M3", 0, 16, False),
    ("ExLPose-GR3", "exlpose_ocn", "exlpose_ocn_RICOH3", 0, 16, False)]
FP_TIERS = (0.004, 0.03)  # HardNeg FP/img budgets every package is scored at next to the 0.10 deploy point (the stock 2nd runs at 0.004)
FOUND_IOA = 0.6  # body "found": IoU >= 0.5, or >= 60 % of the detection inside the GT (the stock body class is a torso box)
FOUND_MIN_AREA_RATIO = 0.08  # prevent tiny noise boxes (e.g. 12px) inside a large full-body GT from counting as "found"


def exlpose_sets(gain=0.0):
    """ExLPose body sets; gain > 0 -> the same sets on digitally gained input, "@g<gain>" appended to names and sources."""
    sfx, ld = (f"@g{gain:g}", "_g") if gain else ("", "")
    return [(n + sfx, l + ld, src + sfx, cls, ms, ex) for n, l, src, cls, ms, ex in EXLPOSE_SETS]


def iou_mat(a, b):
    ix = (np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])).clip(0)
    iy = (np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])).clip(0)
    inter = ix * iy
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-6)


def match_det(det, gt, thr=0.5):
    """Score-ordered greedy one-to-one IoU matching (det already score-sorted) -> det index per GT or -1."""
    m = -np.ones(len(gt), int)
    if len(det) == 0 or len(gt) == 0:
        return m
    ious, used = iou_mat(det[:, :4], gt[:, :4]), np.zeros(len(gt), bool)
    for i in range(len(det)):
        row = np.where(used, 0.0, ious[i])
        j = int(row.argmax())
        if row[j] >= thr:
            used[j], m[j] = True, i
    return m


def n_tp(det, gt, thr=0.5):
    return int((match_det(det, gt, thr) >= 0).sum())


def match_found(det, gt, m, ioa=FOUND_IOA, min_area_ratio=FOUND_MIN_AREA_RATIO):
    """match_det result m extended to the found rule: a GT without an IoU match takes an unused detection that has >= ioa of
    its own area inside it AND area(det)/area(gt) >= min_area_ratio (detections in score order). -> det index per GT or -1."""
    m = m.copy()
    free, todo = np.setdiff1d(np.arange(len(det)), m), np.where(m < 0)[0]
    if len(free) and len(todo):
        d, g = det[free, :4], gt[todo, :4]
        ix = (np.minimum(d[:, None, 2], g[None, :, 2]) - np.maximum(d[:, None, 0], g[None, :, 0])).clip(0)
        iy = (np.minimum(d[:, None, 3], g[None, :, 3]) - np.maximum(d[:, None, 1], g[None, :, 1])).clip(0)
        area_d = np.maximum((d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1]), 1e-6)
        area_g = np.maximum((g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]), 1e-6)
        ioas = ix * iy / area_d[:, None]  # [free, todo]
        if min_area_ratio > 0:
            ioas = np.where((area_d[:, None] / area_g[None, :]) >= min_area_ratio, ioas, 0.0)
        taken = np.zeros(len(todo), bool)
        for a in range(len(free)):
            row = np.where(taken, 0.0, ioas[a])
            j = int(row.argmax())
            if row[j] >= ioa:
                taken[j], m[todo[j]] = True, free[a]
    return m


def drop_ignored_fp(det, m, ign, ioa_thr=0.5):
    """Count unmatched detections that do NOT fall inside cls=-1 ignore regions (CrowdHuman/pseudo-label shields)."""
    if len(det) == 0:
        return 0
    matched_idx = set(int(x) for x in m if x >= 0)
    unmatched = [i for i in range(len(det)) if i not in matched_idx]
    if not unmatched or ign is None or len(ign) == 0:
        return len(det)
    d, ig = det[unmatched, :4], ign[:, :4]
    ix = (np.minimum(d[:, None, 2], ig[None, :, 2]) - np.maximum(d[:, None, 0], ig[None, :, 0])).clip(0)
    iy = (np.minimum(d[:, None, 3], ig[None, :, 3]) - np.maximum(d[:, None, 1], ig[None, :, 1])).clip(0)
    area_d = np.maximum((d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1]), 1e-6)
    in_ign = ((ix * iy / area_d[:, None]).max(axis=1) >= ioa_thr)
    return len(det) - int(in_ign.sum())


def nms_int(b, s, thr):
    """Firmware NMS: greedy, score-descending, suppress IoU > thr, inclusive integer areas."""
    order, keep = np.argsort(-s, kind="stable"), []
    area = (b[:, 2] - b[:, 0] + 1) * (b[:, 3] - b[:, 1] + 1)
    while order.size:
        i, r = order[0], order[1:]
        keep.append(i)
        iw = (np.minimum(b[i, 2], b[r, 2]) - np.maximum(b[i, 0], b[r, 0]) + 1).clip(0)
        ih = (np.minimum(b[i, 3], b[r, 3]) - np.maximum(b[i, 1], b[r, 1]) + 1).clip(0)
        inter = iw * ih
        order = r[inter / (area[i] + area[r] - inter) <= thr]
    return np.array(keep, dtype=int)


class Firmware:
    def __init__(self, gx, gy, st, grid_add=0.5):
        self.gx, self.gy, self.st, self.grid_add = gx, gy, st, grid_add

    def export(self, raw, c):
        y = raw.clone()
        y[..., 0:2] += self.grid_add
        y[..., 4] = torch.sigmoid(raw[..., 4] + c)
        y[..., 5:7] = torch.sigmoid(raw[..., 5:7])
        return y

    @staticmethod
    def qparams(y):
        lo, hi = min(float(y.min()), 0.0), max(float(y.max()), 0.0)
        scale = (hi - lo) / 255.0
        return scale, int(min(255, max(0, round(-lo / scale))))

    def decode(self, y, clip, q=None, thr=0.15, nms=0.30, topk=10, argmax=True):
        """y [1680,7] camera output (float) or q = (scale, zp) to quantize it. -> {cls: det [K,5] np, score-desc}."""
        if q is not None:
            scale, zp = q
            code = torch.clamp(torch.round(y / scale) + zp, 0, 255)
            v, alive = (code - zp) * scale, code[:, 4] != zp
        else:
            v, alive = y, torch.ones(y.shape[0], dtype=torch.bool)
        sc = v[:, 4:5] * v[:, 5:7]
        ok = (sc > thr) & alive[:, None]
        cx, cy = (self.gx + v[:, 0]) * self.st, (self.gy + v[:, 1]) * self.st
        bw, bh = torch.exp(v[:, 2]) * self.st, torch.exp(v[:, 3]) * self.st
        cw, ch = clip
        bx = torch.stack([torch.trunc(cx - 0.5 * bw).clamp(0, cw - 1), torch.trunc(cy - 0.5 * bh).clamp(0, ch - 1),
                          torch.trunc(cx + 0.5 * bw).clamp(0, cw - 1), torch.trunc(cy + 0.5 * bh).clamp(0, ch - 1)], 1)
        if argmax:
            sm = torch.where(ok, sc, torch.full_like(sc, -1.0))
            best = sm.argmax(1)  # first max wins on ties, as the firmware's strict '>' over c = 0, 1
            sel = [(sm.max(1).values > thr) & (best == c) for c in (0, 1)]
        else:
            sel = [ok[:, c] for c in (0, 1)]
        out = {}
        for c in (0, 1):
            b, s = bx[sel[c]].numpy(), sc[sel[c], c].numpy()
            k = nms_int(b, s, nms)[:topk] if len(s) else np.zeros(0, int)
            out[c] = np.concatenate([b[k], s[k, None]], 1) if len(k) else np.zeros((0, 5))
        return out


def firmware_for(contract):
    """Firmware decoder for a checkpoint contract (grid offset added at export)."""
    gx, gy, _, _, st = T.build_anchors(torch.device("cpu"))
    return Firmware(gx, gy, st, grid_add=float(contract["grid_off"]))


def clip_of(rect):
    """topleft content rect (x0, y0, x1, y1) -> firmware clip (clip_w, clip_h)."""
    return int(round(rect[2])), int(round(rect[3]))


def remap_jsonl(src, img_dir):
    """Copy of a cached jsonl whose image paths belong to another machine: every img -> img_dir/<xx>/<hash>.jpg (the last two
    path components of a cache_480 path). -> src itself when all its images exist here, else a temp file (remove it once the
    dataset constructor has parsed it)."""
    recs = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    if all(os.path.exists(r["img"]) for r in recs):
        return src
    fd, out = tempfile.mkstemp(suffix=".jsonl")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in recs:
            r["img"] = os.path.join(img_dir, *r["img"].rsplit("/", 2)[-2:])
            f.write(json.dumps(r) + "\n")
    return out


def build_set_gt(imgs_meta, sets=SETS):
    """Filter GT once per set, keeping source images with empty GT for false-positive scoring."""
    set_gt = {}
    for name, _, src, cls, ms, ex in sets:
        items = []
        for i, (s, gt, rect) in enumerate(imgs_meta):
            if s != src:
                continue
            g = gt[gt[:, 4] == cls]
            g = g[np.maximum(g[:, 2] - g[:, 0], g[:, 3] - g[:, 1]) >= ms] if len(g) else g
            if ex and len(g):
                g = T.face_to_head_gt(torch.from_numpy(g), rect).numpy()
            items.append((i, g))
        set_gt[name] = items
    return set_gt


def save_raw_npz(path, raw, imgs_meta, hn_idx, hncoco_idx, calib, contract, sets):
    """npz schema: raw [N,1680,7] float32 (model head output, pre-export) | source [N] str | gt [sum G,5] float32
    (x1,y1,x2,y2,cls in 320x256 letterbox coords; cls -1 = ignore) with gt_off [N+1] int64 (image i = gt[off[i]:off[i+1]])
    | rect [N,4] float32 content rect (x0,y0,x1,y1) | hn_idx, hncoco_idx, calib_idx int64 | contract, sets: JSON str."""
    gts = [np.asarray(m[1], np.float32).reshape(-1, 5) for m in imgs_meta]
    np.savez(path, raw=raw.float().numpy(), source=np.array([m[0] for m in imgs_meta]),
             gt=np.concatenate(gts) if gts else np.zeros((0, 5), np.float32),
             gt_off=np.cumsum([0] + [len(g) for g in gts]).astype(np.int64),
             rect=np.array([m[2] for m in imgs_meta], np.float32).reshape(-1, 4),
             hn_idx=np.array(hn_idx, np.int64), hncoco_idx=np.array(hncoco_idx, np.int64), calib_idx=np.array(calib, np.int64),
             contract=json.dumps(contract), sets=json.dumps(sets))


def load_raw_npz(path):
    """-> dict(raw torch [N,1680,7], imgs_meta [(source, gt np [G,5], rect tuple)], hn_idx, hncoco_idx, calib, contract, sets)."""
    z = np.load(path, allow_pickle=False)
    off, gt = z["gt_off"], z["gt"]
    meta = [(str(s), gt[off[i]:off[i + 1]].copy(), tuple(float(v) for v in z["rect"][i])) for i, s in enumerate(z["source"])]
    return {"raw": torch.from_numpy(z["raw"]), "imgs_meta": meta, "hn_idx": z["hn_idx"].tolist(),
            "hncoco_idx": z["hncoco_idx"].tolist(), "calib": z["calib_idx"].tolist(),
            "contract": json.loads(str(z["contract"])), "sets": [tuple(s) for s in json.loads(str(z["sets"]))]}


class Sim:
    """Firmware-path scoring over collected raw head outputs (used by main() and by npz consumers)."""

    def __init__(self, raw, imgs_meta, contract, sets=SETS, hn_idx=None, hncoco_idx=None, calib=None):
        self.raw, self.meta, self.contract, self.sets = raw, imgs_meta, contract, list(sets)
        self.fw = firmware_for(contract)
        self.hn_idx = [i for i, mt in enumerate(imgs_meta) if mt[0] == HN_SRC] if hn_idx is None else list(hn_idx)
        self.hncoco_idx = ([i for i, mt in enumerate(imgs_meta) if mt[0] == HNCOCO_SRC] if hncoco_idx is None
                           else list(hncoco_idx))
        self.calib = [i for i, mt in enumerate(imgs_meta) if mt[0] != HN_SRC][:256] if calib is None else list(calib)
        self.set_gt = build_set_gt(imgs_meta, self.sets)
        self.q = None  # fixed output quantisation (scale, zp) of an unpacked package (compiler/unpack_stock_nbg.py)

    @classmethod
    def from_npz(cls, path):
        d = load_raw_npz(path)
        return cls(d["raw"], d["imgs_meta"], d["contract"], d["sets"], d["hn_idx"], d["hncoco_idx"], d["calib"])

    def save_npz(self, path):
        save_raw_npz(path, self.raw, self.meta, self.hn_idx, self.hncoco_idx, self.calib, self.contract, self.sets)

    def clip(self, i):
        return clip_of(self.meta[i][2])

    def run(self, c, quant, y=None, **kw):
        """One operating point: export at obj shift c (or a given camera-output y), optional output quantization from
        the calibration subset, firmware decode -> FP/img on HardNeg (and HN-COCO if present) + per-set R/P."""
        fw = self.fw
        y = fw.export(self.raw, c) if y is None else y
        q = (self.q or fw.qparams(y[self.calib])) if quant else None
        dets = {}

        def get(i):
            if i not in dets:
                dets[i] = fw.decode(y[i], self.clip(i), q=q, **kw)
            return dets[i]
        res = {"c": round(c, 3), "quant": quant, "scale_zp": q,
               "hardneg_fp_per_img": round(sum(len(get(i)[0]) + len(get(i)[1]) for i in self.hn_idx) / len(self.hn_idx), 3)}
        if self.hncoco_idx:
            res["hncoco_fp_per_img"] = round(sum(len(get(i)[0]) + len(get(i)[1]) for i in self.hncoco_idx)
                                             / len(self.hncoco_idx), 3)
        levels = set()
        for name, _, _, cls, ms, _ in self.sets:
            tp = ng = nd = nd_found = rich = found = 0
            scores = []
            for i, g in self.set_gt[name]:
                d = get(i)[cls]
                levels.update(np.round(d[:, 4], 6).tolist())
                d = d[np.maximum(d[:, 2] - d[:, 0], d[:, 3] - d[:, 1]) >= 0.75 * ms] if len(d) else d
                raw_gt = self.meta[i][1]
                ign = raw_gt[raw_gt[:, 4] < 0] if len(raw_gt) else None
                mi = match_det(d, g)
                mf = match_found(d, g, mi)
                tp += int((mi >= 0).sum())
                ng += len(g)
                nd += drop_ignored_fp(d, mi, ign)
                nd_found += drop_ignored_fp(d, mf, ign)
                rich += (len(g) > 10)
                found += int((mf >= 0).sum())
                scores += d[mf[mf >= 0], 4].tolist()
            res[name] = {"R": round(tp / max(ng, 1), 3), "P": round(tp / max(nd, 1), 3), "n_gt": ng, "imgs_gt>10": rich,
                         "found_R": round(found / max(ng, 1), 3), "found_P": round(found / max(nd_found, 1), 3),
                         "score_med": round(float(np.median(scores)), 4) if scores else None}
        res["distinct_score_levels"] = len(levels)
        return res

    def neg_fp(self, c, idx=None):
        """FP/img over negative images idx (default HardNeg) at obj shift c, deploy quantization."""
        idx = self.hn_idx if idx is None else idx
        fw = self.fw
        y = fw.export(self.raw[idx], c)
        q = self.q or fw.qparams(fw.export(self.raw[self.calib], c))
        return sum(sum(len(v) for v in fw.decode(y[j], self.clip(i), q=q).values()) for j, i in enumerate(idx)) / len(idx)

    def calibrate(self, target, idx=None):
        """obj shift c with FP/img(idx) ~ target (bisection; FP grows with c). idx default HardNeg; C2 = hn + hncoco."""
        lo, hi = -12.0, 2.0  # keep FP(lo) <= target < FP(hi)
        f_lo, f_hi = self.neg_fp(lo, idx), self.neg_fp(hi, idx)
        while not f_lo <= target < f_hi and hi < 10.0:  # a package that does not reach the budget at +2 (the unpacked stock)
            hi += 2.0
            f_hi = self.neg_fp(hi, idx)
        if not f_lo <= target < f_hi:
            raise SystemExit(f"obj shift bracket [{lo}, {hi}] does not contain FP/img {target}: FP {f_lo:.3f} .. {f_hi:.3f}")
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if self.neg_fp(mid, idx) > target else (mid, hi)
        return lo


def int8_export_args(directory, shift=None, scale=None, pivot=None):
    """Tie the float reference to the exporter, including older shift-only packages."""
    path = os.path.join(os.path.dirname(os.path.abspath(directory)), "export_meta.json")
    meta = {}
    if os.path.isfile(path):
        with open(path) as f:
            meta = json.load(f)

    def resolve(name, value, default=None):
        if name in meta:
            recorded = float(meta[name])
            if value is not None and not np.isclose(value, recorded, rtol=0, atol=1e-7):
                raise ValueError(f"{name}={value} conflicts with {path} ({recorded})")
            value = recorded
        if value is None:
            value = default
        if value is None or not np.isfinite(value):
            raise ValueError(f"finite {name} required via export metadata or CLI")
        return float(value)

    if scale is None and "obj_scale" not in meta:
        print("Legacy export: assuming obj_scale=1. For Sharp20 pass --obj-scale 2 --obj-pivot -1.7346.", flush=True)
    scale = resolve("obj_scale", scale, 1.0)
    if scale <= 0:
        raise ValueError("obj_scale must be positive")
    return resolve("obj_shift", shift), scale, resolve("obj_pivot", pivot, -1.7346)


def int8_reference(fw, raw, shift, scale, pivot):
    """Only channel 4 is sharpened. Keep the unmodified logits for NPZ and calibration."""
    if scale != 1.0:
        raw = raw.clone()
        raw[..., 4] = scale * (raw[..., 4] - pivot) + pivot
    return fw.export(raw, shift)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--key", default="model")
    ap.add_argument("--data-dir", default=os.path.expanduser("~/lumix-acuity/datasets/unified"))
    ap.add_argument("--extra-jsonl", default="eval_extra_v2_2_cached.jsonl")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--out", default="fw_sim.json")
    ap.add_argument("--device", default="cuda", help="cpu: when the GPU is busy with training")
    ap.add_argument("--dump-inputs", default="", help="write the eval inputs as PNG + dataset.txt (Acuity INT8 full-eval)")
    ap.add_argument("--int8-dir", default="", help="pegasus quantized inference over --dump-inputs (iter_<i>_*_1680_7.tensor)")
    ap.add_argument("--int8-c", type=float, default=None, help="obj shift baked into that INT8 model (export_meta.json)")
    ap.add_argument("--obj-scale", type=float, help="INT8 float reference scale (Sharp20: 2)")
    ap.add_argument("--obj-pivot", type=float, help="INT8 float reference pivot (Sharp20: -1.7346)")
    ap.add_argument("--fp-extra", default="", help="extra HardNeg FP/img budgets to calibrate + score next to FP_TIERS, e.g. 0.05,0.2")
    ap.add_argument("--coco-jsonl", default="", help="V2.4 COCO eval (COCO-Body/Head + HN-COCO) -> extra sets and C2 rows")
    ap.add_argument("--exlpose-dir", default="", help="dir with eval_exlpose_{test,ocn}_cached.jsonl + cache_480/: real-camera low light")
    ap.add_argument("--exlpose-gain", type=float, default=0.0, help="with --exlpose-dir: also score every ExLPose set on a digitally gained copy "
                    "of the input (gain to a frame mean of this value, cap x64 - the datasets/build_exlpose.py rule of the training copy; the "
                    "cached frames are almost black at 8 bit)")
    ap.add_argument("--save-raw", default="", help="save raw head outputs + GT + index sets (npz, see save_raw_npz)")
    ap.add_argument("--from-raw", default="", help="reuse the raw head outputs of such an npz instead of running the model; only sets the "
                    "npz lacks (e.g. --exlpose-dir) are inferred and appended, the saved image order is kept")
    a = ap.parse_args()
    if a.int8_dir:
        try:
            a.int8_c, a.obj_scale, a.obj_pivot = int8_export_args(a.int8_dir, a.int8_c, a.obj_scale, a.obj_pivot)
        except (ValueError, TypeError) as exc:
            ap.error(str(exc))
    elif a.obj_scale is not None or a.obj_pivot is not None:
        ap.error("--obj-scale and --obj-pivot apply to the --int8-dir comparison")
    assert not (a.from_raw and a.dump_inputs), "--dump-inputs needs the full inference pass"
    if a.dump_inputs:
        os.makedirs(a.dump_inputs, exist_ok=True)
    dumped = []
    dev = torch.device(a.device)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    contract = ck.get("contract", T.LEGACY)
    T.set_contract(contract)  # reference decode below uses the training-time grid offset
    print(f"contract: {contract}", flush=True)
    d = load_raw_npz(a.from_raw) if a.from_raw else None
    saved = [tuple(s) for s in d["sets"]] if d else []
    sets = (saved or SETS) + [s for s in (COCO_SETS if a.coco_jsonl else []) + (EXLPOSE_SETS + exlpose_sets(a.exlpose_gain) if a.exlpose_dir else [])
                              if s not in saved]
    have = {mt[0] for mt in d["imgs_meta"]} if d else set()
    src_of = {}
    for s in sets:
        src_of.setdefault(s[1], set()).add(s[2])
    want = set().union(*src_of.values()) | {HN_SRC} | ({HNCOCO_SRC} if a.coco_jsonl else set())
    ex = (lambda f: remap_jsonl(os.path.join(a.exlpose_dir, f), os.path.join(a.exlpose_dir, "cache_480"))) if a.exlpose_dir else None
    files = {"val": "val_v2_cached.jsonl", "ufdd": "ufdd_v2_cached.jsonl", "extra": a.extra_jsonl, "coco": a.coco_jsonl,
             "exlpose_test": "eval_exlpose_test_cached.jsonl", "exlpose_ocn": "eval_exlpose_ocn_cached.jsonl"}
    plan = [(tag, 0.0, "") for tag in files]  # loader tag, input gain, source suffix
    if a.exlpose_gain:
        files["exlpose_test_g"], files["exlpose_ocn_g"] = files["exlpose_test"], files["exlpose_ocn"]
        plan += [(t, a.exlpose_gain, f"@g{a.exlpose_gain:g}") for t in ("exlpose_test_g", "exlpose_ocn_g")]
    loaders = []
    for tag, gain, sfx in plan:  # in this order: the 256-image calibration subset (first images of "val") is unchanged
        if src_of.get(tag, set()) <= have:
            continue  # --from-raw: these images are in the npz
        f = files[tag]
        f = ex(f) if tag.startswith("exlpose") else os.path.join(a.data_dir, f)
        ds = T.S5M2XDatasetV2(f, is_train=False, with_depth=False, eval_align="topleft", **({"max_items": 1500} if tag == "val" else {}))
        missing = [r["img"] for r in ds.recs if r["source"] + sfx in want and not os.path.exists(r["img"])]
        if missing:  # the dataset hands back a black frame for a missing file, which would be scored like a real image
            raise SystemExit(f"{tag}: {len(missing)} image files missing, e.g. {missing[:3]}")
        if f.startswith(tempfile.gettempdir()):
            os.remove(f)  # remapped copy: the dataset constructor has parsed it
        loaders.append((tag, torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=False, num_workers=4, collate_fn=T.collate_fn), gain, sfx))
    m = None
    if loaders:
        m = S5M2XShuffleYOLOX(num_classes=2, **ck.get("arch", {}))  # V2.5 wide teachers save {"width", "fp"}
        m.load_state_dict(ck[a.key])
        m = m.to(dev).eval()
    raws, imgs_meta = [], []  # per image: (source, gt [G,5] np, content rect)
    imgs_meta = [tuple(mt) for mt in d["imgs_meta"]] if d else imgs_meta
    with torch.no_grad():
        for lk, ld, gain, sfx in loaders:
            for x, bl, _, _, _, srcs, aux, _ in ld:
                xf = T.to_gpu_img(x, dev)
                if gain:  # digital gain to a frame mean of `gain` (cap x64) over the content pixels, before the 8-bit camera input
                    content = aux[:, :1].to(dev)
                    luma = (xf * content).sum((1, 2, 3)) / (3.0 * content.sum((1, 2, 3))).clamp(min=1.0)
                    xf = (xf * torch.clamp(gain / luma.clamp(min=1e-4), max=64.0).view(-1, 1, 1, 1)).clamp(0.0, 1.0)
                xin = GpuCameraAug.nv12_subsample(xf).mul(255.0).round().div(255.0)  # 8-bit camera input
                p = m(xin).float().cpu()
                for b, s in enumerate(srcs):
                    if s + sfx in want:
                        if a.dump_inputs:
                            f = os.path.abspath(os.path.join(a.dump_inputs, f"eval_{len(raws):05d}.png"))
                            rgb = xin[b].mul(255.0).round().byte().permute(1, 2, 0).cpu().numpy()
                            cv2.imwrite(f, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                            dumped.append(f)
                        raws.append(p[b])
                        imgs_meta.append((s + sfx, bl[b].numpy(), T.content_rect(aux[b, 0])))
    raw = torch.cat([d["raw"], torch.stack(raws)]) if d and raws else (d["raw"] if d else torch.stack(raws))
    print(f"collected {len(raw)} images" + (f" ({len(d['raw'])} reused from {a.from_raw})" if d else ""), flush=True)
    if a.dump_inputs:
        open(os.path.join(a.dump_inputs, "dataset.txt"), "w").write("\n".join(dumped) + "\n")
        print(f"wrote {len(dumped)} PNGs + dataset.txt to {a.dump_inputs}", flush=True)
    yq = None
    if a.int8_dir:
        fs = {int(os.path.basename(f).split("_")[1]): f for f in glob.glob(os.path.join(a.int8_dir, "iter_*_1680_7.tensor"))}
        assert sorted(fs) == list(range(len(raw))), f"{len(fs)} INT8 outputs for {len(raw)} images"
        yq = torch.from_numpy(np.stack([np.fromfile(fs[i], dtype=np.float32, sep=" ").reshape(1680, 7) for i in range(len(raw))]))
    gx, gy, ax, ay, st = T.build_anchors(torch.device("cpu"))
    sim = Sim(raw, imgs_meta, contract, sets, d["hn_idx"], d["hncoco_idx"], d["calib"]) if d else Sim(raw, imgs_meta, contract, sets)
    fw, hn_idx, set_gt, run = sim.fw, sim.hn_idx, sim.set_gt, sim.run
    if "unpack" in ck:  # unpacked package: the camera decodes the grid the package was built with, not one calibrated here
        sim.q = (float(ck["unpack"]["output_scale"]), int(ck["unpack"]["output_zp"]))
        print(f"fixed output quantisation of the unpacked package: scale {sim.q[0]:.10g} zp {sim.q[1]}", flush=True)
    if a.save_raw:
        sim.save_npz(a.save_raw)
        print(f"saved raw outputs to {a.save_raw}", flush=True)

    R = {"A naive c=0 quant": run(0.0, True)}
    try:
        c_star = sim.calibrate(0.10)
    except SystemExit as e:  # a package whose HardNeg FP/img stays below 0.10 at every obj shift (the unpacked stock)
        c_star = None
        print(f"no calibrated obj shift ({e}); c = 0 rows only", flush=True)
    if c_star is not None:
        print(f"calibrated obj shift c = {c_star:.3f} (HardNeg FP/img {sim.neg_fp(c_star):.3f})", flush=True)
        R.update({"B calibrated float": run(c_star, False), "C calibrated quant (deploy)": run(c_star, True),
                  "C' no top-10": run(c_star, True, topk=10 ** 6), "C' no argmax": run(c_star, True, argmax=False),
                  "C' NMS 0.5": run(c_star, True, nms=0.5)})
    else:
        R.update({"A' no top-10": run(0.0, True, topk=10 ** 6), "A' NMS 0.5": run(0.0, True, nms=0.5)})
    for t in sorted(FP_TIERS + tuple(float(v) for v in a.fp_extra.split(",") if v)):  # same deploy path at other HardNeg budgets
        try:
            c_t = sim.calibrate(t)
        except SystemExit as e:
            print(f"HardNeg FP/img {t:g} not reachable, no tier row ({e})", flush=True)
            continue
        if t in FP_TIERS:
            c_t = round(c_t, 3)  # the reported c: temporal_eval_dancetrack.py decodes the tier rows at exactly this value
        R[f"C @HardNeg FP {t:g}"] = run(c_t, True)
    c2 = None
    if sim.hncoco_idx and c_star is not None:  # C2: obj shift calibrated on HardNeg + HN-COCO pooled
        c2 = sim.calibrate(0.10, sim.hn_idx + sim.hncoco_idx)
        print(f"C2 obj shift c = {c2:.3f} (HardNeg+HN-COCO FP/img {sim.neg_fp(c2, sim.hn_idx + sim.hncoco_idx):.3f}, "
              f"HN-COCO alone {sim.neg_fp(c2, sim.hncoco_idx):.3f}, {len(sim.hncoco_idx)} images)", flush=True)
        R["C2 calibrated quant (HN+HN-COCO)"] = run(c2, True)
    if yq is not None:  # Acuity INT8 graph (dequantized output = the uint8 grid) vs our output-only quant at the same c
        reference = int8_reference(fw, raw, a.int8_c, a.obj_scale, a.obj_pivot)
        R[f"C at INT8 c={a.int8_c:.3f}"] = run(a.int8_c, True, y=reference)
        R["E Acuity INT8 (deploy)"] = run(a.int8_c, False, y=yq)
        d = (yq - reference).abs()
        d_int8 = d.mean((0, 1)).tolist()
        del d, reference
        print("Acuity INT8 vs float export |diff| mean per ch:", np.round(d_int8, 4).tolist(), flush=True)

        # INT8 operating point: shift the INT8 obj in logit space by delta (≈ rebuilding with obj bias c + delta; the
        # bias add is exact in the int32 accumulator, only the output re-quantization is ignored) to put HardNeg FP/img
        # back at 0.10 -> suggested export c for the rebuild.
        # Diagnostic delta in the deployed logit space. Rebuild to validate the actual grid.
        def int8_shift(dl):
            y = yq.clone()
            o = y[..., 4]
            y[..., 4] = torch.where(o > 0, torch.sigmoid(torch.logit(o.clamp(1e-4, 1 - 1e-4)) + dl), o)
            return y

        def hn_fp_q(dl):
            y = int8_shift(dl)
            return sum(sum(len(v) for v in fw.decode(y[i], sim.clip(i)).values()) for i in hn_idx) / len(hn_idx)
        lo, hi = -3.0, 3.0
        if hn_fp_q(lo) <= 0.10 < hn_fp_q(hi):
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                lo, hi = (lo, mid) if hn_fp_q(mid) > 0.10 else (mid, hi)
            R[f"E' INT8 obj {lo:+.3f} (approx; rebuild c={a.int8_c + lo:.4f})"] = run(a.int8_c + lo, False, y=int8_shift(lo))
            print(f"Approximate deployed logit delta {lo:+.4f}, verify by rebuilding at c={a.int8_c + lo:.6f}", flush=True)

    # reference: eval_sweep protocol (our decode, per-class NMS 0.5, no cap) at HardNeg FP/img = 0.10, topleft
    with torch.no_grad():
        dd = {i: {c: T.decode_and_nms(raw[i], ax, ay, st, c, score_thr=0.05, iou_thr=0.50).numpy() for c in (0, 1)}
              for i in set(hn_idx) | {i for v in set_gt.values() for i, _ in v}}
    hs = np.sort(np.concatenate([dd[i][c][:, 4] for i in hn_idx for c in (0, 1)]))[::-1]
    k = int(0.10 * len(hn_idx))
    t = float(hs[k]) + 1e-6 if len(hs) > k else 0.05
    ref = {"thr": round(t, 4), "hardneg_fp_per_img": round(float((hs >= t).sum()) / len(hn_idx), 3)}
    for name, _, _, cls, ms, _ in sets:
        tp = ng = nd = 0
        for i, g in set_gt[name]:
            d = dd[i][cls]
            d = d[(d[:, 4] >= t) & (np.maximum(d[:, 2] - d[:, 0], d[:, 3] - d[:, 1]) >= 0.75 * ms)]
            tp, ng, nd = tp + n_tp(d, g), ng + len(g), nd + len(d)
        ref[name] = {"R": round(tp / max(ng, 1), 3), "P": round(tp / max(nd, 1), 3)}
    R["D reference op-point (NMS 0.5, no cap)"] = ref

    out = {"ckpt": a.ckpt, "c_star": c_star, "stock_scale_zp": STOCK, "results": R}
    if yq is not None:
        out["int8_reference"] = {"obj_shift": a.int8_c, "obj_scale": a.obj_scale, "obj_pivot": a.obj_pivot,
                                 "mean_abs_error_by_channel": d_int8}
    if c2 is not None:
        out["c2"] = c2
    json.dump(out, open(a.out, "w"), indent=1)
    names = [s[0] for s in sets]
    hc = bool(sim.hncoco_idx)
    print(f"{'variant':40s} {'FP/img':>7s} " + (f"{'HNCOCO':>7s} " if hc else "") + " ".join(f"{n:>13s}" for n in names)
          + "  levels  scale/zp")
    for v, r in R.items():
        sz = r.get("scale_zp")
        print(f"{v:40s} {r['hardneg_fp_per_img']:7.3f} " + (f"{r.get('hncoco_fp_per_img', float('nan')):7.3f} " if hc else "")
              + " ".join(f"{r[n]['R']:.3f}/{r[n]['P']:.2f}".rjust(13) for n in names)
              + f"  {r.get('distinct_score_levels', '-'):>6}  " + (f"{sz[0]:.5f}/{sz[1]}" if sz else "-"))
    body = [s[0] for s in sets if s[3] == 0]
    print(f"\nbody found rate (IoU 0.5 or IoA {FOUND_IOA}) / median score of the found positives:")
    print(f"{'variant':40s} {'c':>7s} " + " ".join(f"{n:>19s}" for n in body))
    for v, r in R.items():
        if "found_R" in r[body[0]]:
            cell = lambda n: f"{r[n]['found_R']:.3f}" + (f"/{r[n]['score_med']:.3f}" if r[n]["score_med"] is not None else "/-")
            print(f"{v:40s} {r['c']:7.3f} " + " ".join(cell(n).rjust(19) for n in body))
    main_row = R.get("C calibrated quant (deploy)", R["A naive c=0 quant"])
    print("GT-rich images (>10 GT) per set:", {n: main_row[n]['imgs_gt>10'] for n in names})
    print(f"stock 2nd-slot output scale/zp: {STOCK[0]}/{STOCK[1]}; saved {a.out}")


if __name__ == "__main__":
    main()
