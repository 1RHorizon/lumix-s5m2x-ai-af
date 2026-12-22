"""S5M2X hm_d_nw_2nd V2 Trainer — Contract-Exact:
  - Architecture : S5M2XShuffleYOLOX(num_classes=2, fp=64) -> 0.94M params, 361 ops,
                   pool.size=502 KB (<=677 KB), native 0x00010014 .nb=1.31 MB (<=1.44 MB).
  - Input        : Letterbox 320x256 (3:2 -> 320x212 + 22px black bars; 16:9 -> 320x180 + 38px) + NV12 4:2:0.
  - Output       : [B, 1680, 7] = [dx, dy, log(w/stride), log(h/stride), obj_logit, cls_body_logit, cls_head_logit]
                   score = sigmoid(obj) * sigmoid(cls)  (pre-sigmoid logits, matching stock scale~0.0227 zp~125).
  - Data (cached): 36,328 imgs @ 480px fast cache:
                   CrowdHuman (body+head) + WIDER FACE (face->expanded head, body masked)
                   + ExDark People (dark body, head masked) + ExDark HardNeg (2500) + UFDD Distractor (3450).
  - GPU Aug (V2.1): camera_aug.GpuCameraAug — depth-aware layered thin-lens defocus (Depth Anything V2 disparity,
                   r <= 14 px, normalised conv: no letterbox bleed), highlight boost, motion, ISO, V-Log, NV12 4:2:0.
                   Per-pixel CoC map -> tiny boxes obliterated by blur become ignore.
  - Eval         : AP@0.5 + Recall/Prec on Foreground for Body, Head, UFDD-Focus/Motion/Dark, DarkFace,
                   Mild(r=1.6)/Heavy(r=6.5) uniform bokeh, DepthBGFocus (AF-miss, r<=10), plus HardNeg FP/img.
"""
import argparse
import copy
import gc
import json
import math
import os
import random
import sys
import time
from array import array

import cv2
cv2.setNumThreads(0)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)  # deployed flat next to its siblings
sys.path += [os.path.join(os.path.dirname(_here), d) for d in ("models", "datasets", "train", "audit")]  # repo layout
from camera_aug import GpuCameraAug
from model_v2 import ARCH_PRESETS, S5M2XShuffleYOLOX, resolve_arch
from precompute_depth import depth_path_for
import kd as KD  # V2.5 extras (obj-IoU target, distillation, repulsion), only used behind their flags
import prune_gmp as PG  # V2.7 --prune-target (gradual magnitude pruning), only used behind its flag


# Firmware decode contract (docs/S5M2X-V27-NPU-DECODE-CONTRACT.md). Defaults reproduce V2.1/V2.2 exactly; --fw-contract
# (V2.3) switches to: box centre (g + dx) * stride as decoded on the camera (label assignment keeps the YOLOX cell-centre
# prior (g + 0.5) * stride), range hinge on the 4 regression channels only (obj/cls get a Sigmoid inside the exported
# model, so their logits need no UINT8 clamp), YOLOX prior bias -4.6, 85% top-left letterbox in training and top-left eval.
GRID_OFF = 0.5      # decode centre = (g + GRID_OFF + dx) * stride
HINGE_ALL = True    # range hinge on all 7 channels (V2.1/V2.2) vs regression channels only (V2.3)
FW_CONTRACT = {"grid_off": 0.0, "hinge_all": False, "prior_bias": -4.6, "topleft_p": 0.85, "eval_align": "topleft"}
LEGACY = {"grid_off": 0.5, "hinge_all": True, "prior_bias": -2.8, "topleft_p": 0.50, "eval_align": "center"}


def set_contract(c):
    global GRID_OFF, HINGE_ALL
    GRID_OFF, HINGE_ALL = float(c["grid_off"]), bool(c["hinge_all"])


# ---------------------------------------------------------------------------
# 1. Letterbox 320x256 Dataset (matches camera 320x212 + 22px black bars!)
# ---------------------------------------------------------------------------
def letterbox_320x256(img_rgb: np.ndarray, boxes: np.ndarray, align_mode: str = "center"):
    """Preserve aspect ratio inside 320x256 with black padding (any channel count, e.g. RGB + disparity).
    align_mode:
      - 'topleft': pad_x=0, pad_y=0 (matches GH7 verified placement)
      - 'center' : centered inside 320x256
      - 'random' : arbitrary valid offset in [0, 320-nw] x [0, 256-nh]
    Returns (canvas, boxes, (pad_x, pad_y, nw, nh)).
    """
    h, w = img_rgb.shape[:2]
    scale = min(320.0 / max(w, 1), 256.0 / max(h, 1))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    canvas = np.zeros((256, 320) + img_rgb.shape[2:], dtype=np.uint8)
    if align_mode == "topleft":
        pad_x, pad_y = 0, 0
    elif align_mode == "random":
        pad_x = random.randint(0, max(0, 320 - nw))
        pad_y = random.randint(0, max(0, 256 - nh))
    else:
        pad_x = (320 - nw) // 2
        pad_y = (256 - nh) // 2
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    if len(boxes):
        boxes = boxes.copy()
        boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale + pad_x
        boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale + pad_y
    return canvas, boxes, (pad_x, pad_y, nw, nh)


def sample_aspect():
    """S5M2X capture modes: 3:2 photo, 16:9 video, 4:3, 1:1, 2:3 vertical portrait; None = keep source aspect."""
    r = random.random()
    if r < 0.35:
        return 3.0 / 2.0
    if r < 0.55:
        return 16.0 / 9.0
    if r < 0.70:
        return 4.0 / 3.0
    if r < 0.80:
        return 1.0
    if r < 0.90:
        return 2.0 / 3.0
    return None


def random_crop_rect(w, h, target_ar):
    scale = random.uniform(0.60, 1.0)
    cw, ch = max(32, int(w * scale)), max(32, int(h * scale))
    if target_ar is not None:
        if cw / max(ch, 1) > target_ar:
            cw = max(32, int(round(ch * target_ar)))
        else:
            ch = max(32, int(round(cw / target_ar)))
    return random.randint(0, max(0, w - cw)), random.randint(0, max(0, h - ch)), cw, ch


def closeup_rect(w, h, boxes, target_ar, max_upsample=2.0, head_max=0.40):
    """85mm-style close-up around a random (non-ignore) GT box: head fills 12%-head_max / body 45-100% of crop height.
    Crop is enlarged until letterbox upsampling of the 480px cache is <= max_upsample (avoids over-soft crops)."""
    b = boxes[random.randrange(len(boxes))]
    bh = max(float(b[3] - b[1]), 1.0)
    ch = bh / (random.uniform(0.12, head_max) if b[4] == 1.0 else random.uniform(0.45, 1.0))
    cw = ch * (target_ar if target_ar is not None else w / max(h, 1))
    s = min(320.0 / cw, 256.0 / ch)
    if s > max_upsample:
        cw, ch = cw * s / max_upsample, ch * s / max_upsample
    cw, ch = max(32, int(round(min(cw, w)))), max(32, int(round(min(ch, h))))
    cx = 0.5 * (b[0] + b[2]) + random.uniform(-0.25, 0.25) * cw
    cy = 0.5 * (b[1] + b[3]) + random.uniform(-0.25, 0.25) * ch
    x0 = int(round(min(max(cx - 0.5 * cw, 0.0), max(0, w - cw))))
    y0 = int(round(min(max(cy - 0.5 * ch, 0.0), max(0, h - ch))))
    return x0, y0, cw, ch


# V2.4c close-up recipe (all off by default = V2.2 behaviour, no extra RNG draws): rotated close-ups for lying /
# sideways heads and forced low-light close-ups. A forced low-light sample is flagged by adding CLOSE_DARK_FLAG to its
# has_depth value; the training loop strips the flag and passes it to GpuCameraAug(force_iso=...).
CLOSE_DARK_FLAG = 2.0


def rot90_boxes(boxes, w, h, k):
    """Exact box transform for np.rot90(img, k) of a w x h image (k=1: 90 deg counter-clockwise, k=3: clockwise)."""
    b = boxes.copy()
    if k == 1:
        b[:, 0], b[:, 1], b[:, 2], b[:, 3] = boxes[:, 1], w - boxes[:, 2], boxes[:, 3], w - boxes[:, 0]
    else:
        b[:, 0], b[:, 1], b[:, 2], b[:, 3] = h - boxes[:, 3], boxes[:, 0], h - boxes[:, 1], boxes[:, 2]
    return b


def rot_boxes_k(boxes, w, h, k):
    """Exact box transform for np.rot90(img, k), k in {1, 2, 3} (90 deg steps counter-clockwise), of a w x h image."""
    if k == 2:
        b = boxes.copy()
        b[:, 0], b[:, 1], b[:, 2], b[:, 3] = w - boxes[:, 2], h - boxes[:, 3], w - boxes[:, 0], h - boxes[:, 1]
        return b
    return rot90_boxes(boxes, w, h, k)


def rotate_full(img, boxes, k):
    """V2.6 --rot-full-p: the whole sample (image + stacked disparity channel + every box incl. cls -1 ignore regions)
    rotated by k x 90 deg counter-clockwise; lossless (pixel permutation), boxes exact."""
    h, w = img.shape[:2]
    img = np.ascontiguousarray(np.rot90(img, k))
    return img, (rot_boxes_k(boxes, w, h, k) if len(boxes) else boxes)


def rotate_small(img, boxes, cx, cy, deg):
    """Rotate img [H,W,C<=4] by deg around (cx, cy) on the same canvas (uncovered corners black, like a crop border).
    Object boxes: axis-aligned box of the ellipse inscribed in the original box (heads / torsos are roughly elliptical):
    half-sizes sqrt(a^2 c^2 + b^2 s^2), sqrt(a^2 s^2 + b^2 c^2) -- exact at 0 deg and much tighter than the rotated-corner
    hull (at 10 deg a 1:2 body box becomes +4% wide / -1% tall instead of +33% / +7%), so the model is not taught loose boxes.
    Ignore regions (cls < 0) take the full rotated-corner hull (conservative)."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), float(deg), 1.0)
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if len(boxes) == 0:
        return img, boxes
    b = boxes.copy()
    t = math.radians(deg)
    c, s = abs(math.cos(t)), abs(math.sin(t))
    ctr = np.stack([0.5 * (boxes[:, 0] + boxes[:, 2]), 0.5 * (boxes[:, 1] + boxes[:, 3]), np.ones(len(boxes))], 1) @ M.T
    a, e = 0.5 * (boxes[:, 2] - boxes[:, 0]), 0.5 * (boxes[:, 3] - boxes[:, 1])
    hw, hh = np.sqrt(a * a * c * c + e * e * s * s), np.sqrt(a * a * s * s + e * e * c * c)
    ign = boxes[:, 4] < 0
    hw[ign], hh[ign] = a[ign] * c + e[ign] * s, a[ign] * s + e[ign] * c
    b[:, 0], b[:, 2] = np.clip(ctr[:, 0] - hw, 0, w), np.clip(ctr[:, 0] + hw, 0, w)
    b[:, 1], b[:, 3] = np.clip(ctr[:, 1] - hh, 0, h), np.clip(ctr[:, 1] + hh, 0, h)
    return img, b


class CompactRecs:
    """V2.5 --compact-recs: the jsonl records as a few flat numpy arrays instead of a list of dicts. A forked DataLoader
    worker writes refcounts / gc headers of every dict it touches, so the parent's list of dicts ends up copied into
    each worker (~0.8 GB RSS per worker on the V2.4 sets); these arrays are never written and stay shared.
    Indexing rebuilds the record dict with the same values (box coordinates kept as float64, as json gave them), so
    S5M2XDatasetV2.__getitem__ is unchanged and returns bit-identical samples."""
    def __init__(self, path=None):
        if path is None:
            return
        img_off, img_buf, src_code, names = array("q", [0]), bytearray(), array("h"), {}
        box_off, xyxy, bcls = array("q", [0]), array("d"), array("h")
        weight, has_cm, cm, has_fo, fo = array("d"), array("b"), array("f"), array("b"), array("d")
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            img_buf += r["img"].encode("utf-8")
            img_off.append(len(img_buf))
            src_code.append(names.setdefault(r["source"], len(names)))
            for b in r["boxes"]:
                assert len(b["xyxy"]) == 4 and b["cls"] == int(b["cls"]), b
                xyxy.extend(float(v) for v in b["xyxy"])
                bcls.append(int(b["cls"]))
            box_off.append(len(bcls))
            weight.append(float(r.get("weight", 1.0)))
            has_cm.append("cls_mask" in r)
            cm.extend([float(v) for v in r["cls_mask"]] if "cls_mask" in r else [0.0, 0.0])
            has_fo.append("full_obj" in r)
            fo.append(float(r["full_obj"]) if "full_obj" in r else 0.0)
        self.img_off, self.img_buf = np.frombuffer(img_off, np.int64).copy(), np.frombuffer(bytes(img_buf), np.uint8).copy()
        self.src_code, self.src_names = np.frombuffer(src_code, np.int16).copy(), list(names)
        self.box_off, self.bcls = np.frombuffer(box_off, np.int64).copy(), np.frombuffer(bcls, np.int16).copy()
        self.xyxy = np.frombuffer(xyxy, np.float64).copy().reshape(-1, 4)
        self.weight, self.fo = np.frombuffer(weight, np.float64).copy(), np.frombuffer(fo, np.float64).copy()
        self.has_cm, self.has_fo = np.frombuffer(has_cm, np.int8).astype(bool), np.frombuffer(has_fo, np.int8).astype(bool)
        self.cm = np.frombuffer(cm, np.float32).copy().reshape(-1, 2)

    def __len__(self):
        return len(self.src_code)

    def __getitem__(self, i):
        b0, b1 = int(self.box_off[i]), int(self.box_off[i + 1])
        xy, cl = self.xyxy[b0:b1].tolist(), self.bcls[b0:b1].tolist()
        r = {"source": self.src_names[int(self.src_code[i])],
             "img": self.img_buf[int(self.img_off[i]):int(self.img_off[i + 1])].tobytes().decode("utf-8"),
             "boxes": [{"xyxy": x, "cls": c} for x, c in zip(xy, cl)], "weight": float(self.weight[i])}
        if self.has_cm[i]:
            r["cls_mask"] = self.cm[i].tolist()
        if self.has_fo[i]:
            r["full_obj"] = float(self.fo[i])
        return r

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def take(self, idx):
        """Records idx (in that order) as a new CompactRecs."""
        idx = np.asarray(idx, dtype=np.int64)
        o = CompactRecs()
        gather = lambda off, data: (np.concatenate([[0], np.cumsum(off[idx + 1] - off[idx])]).astype(np.int64),
                                    np.concatenate([data[off[i]:off[i + 1]] for i in idx]) if len(idx) else data[:0])
        o.img_off, o.img_buf = gather(self.img_off, self.img_buf)
        o.box_off, o.bcls = gather(self.box_off, self.bcls)
        o.xyxy = np.concatenate([self.xyxy[self.box_off[i]:self.box_off[i + 1]] for i in idx]) if len(idx) else self.xyxy[:0]
        o.src_names = self.src_names
        for k in ("src_code", "weight", "fo", "has_cm", "has_fo", "cm"):
            setattr(o, k, getattr(self, k)[idx].copy())
        return o


class S5M2XDatasetV2(Dataset):
    """Maps 3-class unified jsonl into exact hm_d_nw_2nd 2-class target:
       0 = body (CrowdHuman vbox, ExDark People)
       1 = head (CrowdHuman hbox, WIDER/UFDD face expanded slightly to head)
       Hard negatives (ExDark non-people, UFDD distractor): boxes=[], full_label=1.
    Also returns aux uint8 [2,256,320] = (content mask, disparity 0..255) and has_depth.
    """
    def __init__(self, jsonl_path: str, is_train: bool = True, max_items: int = 0, with_depth: bool = True, closeup_head_max: float = 0.40,
                 topleft_p: float = 0.50, eval_align: str = "center", close_crop_p: float = 0.15, rot90_p: float = 0.0,
                 rot_small_p: float = 0.0, rot_small_deg: float = 10.0, close_dark_p: float = 0.0, compact: bool = False,
                 rot_full_p: float = 0.0, rot_full_angles=(90, 180, 270), rot_full_at: str = "src"):
        self.is_train = is_train
        self.topleft_p, self.eval_align = topleft_p, eval_align
        self.with_depth = with_depth
        self.closeup_head_max = closeup_head_max
        self.close_crop_p, self.rot90_p, self.close_dark_p = close_crop_p, rot90_p, close_dark_p
        self.rot_small_p, self.rot_small_deg = rot_small_p, rot_small_deg
        # V2.6 full-frame rotation (off by default: no extra RNG draw). Angles counter-clockwise, multiples of 90.
        assert all(a % 90 == 0 and a % 360 != 0 for a in rot_full_angles) and rot_full_at in ("src", "crop"), (rot_full_angles, rot_full_at)
        self.rot_full_p, self.rot_full_ks, self.rot_full_at = rot_full_p, tuple((a // 90) % 4 for a in rot_full_angles), rot_full_at
        self.gpu_jpeg = False  # V2.5 --gpu-jpeg (train set only): __getitem__ -> gpu_jpeg.plan_sample
        if compact:  # V2.5: same records, numpy-backed (CompactRecs); random.sample picks the same indices for any population
            self.recs = CompactRecs(jsonl_path)
            if max_items > 0 and len(self.recs) > max_items:
                self.recs = self.recs.take(random.Random(42).sample(range(len(self.recs)), max_items))
            return
        self.recs = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
        if max_items > 0 and len(self.recs) > max_items:
            self.recs = random.Random(42).sample(self.recs, max_items)

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, idx):
        if self.gpu_jpeg:
            import gpu_jpeg
            return gpu_jpeg.plan_sample(self, idx)
        r = self.recs[idx]
        src = r["source"]
        img = cv2.imread(r["img"])
        if img is None:
            return (torch.zeros((3, 256, 320), dtype=torch.uint8), torch.zeros((0, 5)), torch.tensor([1.0, 1.0]), 1.0, 1.0, src,
                    torch.zeros((2, 256, 320), dtype=torch.uint8), 0.0)

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        has_depth = 0.0
        dark = False  # V2.4c forced low-light close-up (training only)
        if self.with_depth:
            dpath = depth_path_for(r["img"])
            dmap = cv2.imread(dpath, cv2.IMREAD_GRAYSCALE) if os.path.exists(dpath) else None
            if dmap is not None and dmap.shape == (h, w):
                img = np.dstack([img, dmap])  # geometric aug + letterbox stay pixel-aligned with disparity
                has_depth = 1.0

        b_list = []
        for b in r["boxes"]:
            x1, y1, x2, y2 = b["xyxy"]
            c = b["cls"]
            if c == 0:
                b_list.append([x1, y1, x2, y2, 0.0])  # body
            elif c == 1:
                b_list.append([x1, y1, x2, y2, 1.0])  # head
            elif c == -1:
                b_list.append([x1, y1, x2, y2, -1.0])  # ignore region (V2.2 label cleaning): no obj supervision inside
            elif c == 2:
                # Face -> approximate Head box (hair/ears/chin margin) during training; keep exact face for UFDD eval!
                if self.is_train:
                    bw, bh = x2 - x1, y2 - y1
                    hx1 = max(0.0, x1 - 0.14 * bw)
                    hy1 = max(0.0, y1 - 0.25 * bh)
                    hx2 = min(float(w), x2 + 0.14 * bw)
                    hy2 = min(float(h), y2 + 0.08 * bh)
                    b_list.append([hx1, hy1, hx2, hy2, 1.0])
                else:
                    b_list.append([x1, y1, x2, y2, 1.0])
        boxes = np.array(b_list, dtype=np.float32) if b_list else np.zeros((0, 5), dtype=np.float32)

        if self.is_train:
            # V2.6 --rot-full-at src (default): rotate the source frame first; flip / close-up / rot-small / crop / rot90 then
            # act on the rotated frame, so crops keep the sensor aspect (camera held sideways or upside down)
            if self.rot_full_p > 0 and self.rot_full_at == "src" and random.random() < self.rot_full_p:
                img, boxes = rotate_full(img, boxes, random.choice(self.rot_full_ks))
                h, w = img.shape[:2]
            if random.random() < 0.5:
                img = img[:, ::-1].copy()
                if len(boxes):
                    nx1, nx2 = w - boxes[:, 2], w - boxes[:, 0]
                    boxes[:, 0], boxes[:, 2] = nx1, nx2
            rect = None
            close = False
            real = boxes[boxes[:, 4] >= 0] if len(boxes) else boxes
            if len(real) and random.random() < self.close_crop_p:
                rect = closeup_rect(w, h, real, sample_aspect(), head_max=self.closeup_head_max)
                close = True
            elif random.random() < 0.75:
                rect = random_crop_rect(w, h, sample_aspect())
            if close and self.rot_small_p > 0 and random.random() < self.rot_small_p:  # V2.4c, before the crop: no new borders
                img, boxes = rotate_small(img, boxes, rect[0] + 0.5 * rect[2], rect[1] + 0.5 * rect[3],
                                          random.uniform(-self.rot_small_deg, self.rot_small_deg))
            if rect is not None:
                x0, y0, cw, ch = rect
                img = img[y0 : y0 + ch, x0 : x0 + cw]
                if len(boxes):
                    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]] - x0, 0, cw)
                    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] - y0, 0, ch)
                    bw_, bh_ = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
                    keep = ((bw_ > 4) & (bh_ > 4)) | ((boxes[:, 4] < 0) & (bw_ > 0.5) & (bh_ > 0.5))  # tiny ignore regions stay
                    boxes = boxes[keep]
            if close and self.rot90_p > 0 and random.random() < self.rot90_p:  # V2.4c: lying / sideways heads
                k = random.choice((1, 3))
                ch_, cw_ = img.shape[:2]
                img = np.ascontiguousarray(np.rot90(img, k))
                if len(boxes):
                    boxes = rot90_boxes(boxes, cw_, ch_, k)
            if close and self.close_dark_p > 0 and random.random() < self.close_dark_p:  # V2.4c: low-light close-ups
                dark = True
            # V2.6 --rot-full-at crop: rotate the final crop right before the letterbox (a landscape crop becomes portrait)
            if self.rot_full_p > 0 and self.rot_full_at == "crop" and random.random() < self.rot_full_p:
                img, boxes = rotate_full(img, boxes, random.choice(self.rot_full_ks))

        # Training placement: topleft_p top-left (the camera's placement), the rest 60% centre / 40% random offset
        # (V2.1/V2.2: 50/30/20). Eval: eval_align (V2.3: top-left like the camera).
        if self.is_train:
            am_r = random.random()
            tp = self.topleft_p
            align_mode = "topleft" if am_r < tp else ("center" if am_r < tp + 0.6 * (1.0 - tp) else "random")
        else:
            align_mode = self.eval_align
        img_lb, boxes, (px, py, nw, nh) = letterbox_320x256(img, boxes, align_mode=align_mode)
        aux = np.zeros((2, 256, 320), dtype=np.uint8)
        aux[0, py : py + nh, px : px + nw] = 1  # explicit content mask (pure-black content pixels stay valid)
        if img_lb.shape[2] == 4:
            aux[1] = img_lb[..., 3]
            img_lb = img_lb[..., :3]
        if len(boxes):
            bw_, bh_ = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
            keep = ((bw_ >= 4.0) & (bh_ >= 4.0)) | ((boxes[:, 4] < 0) & (bw_ > 0.5) & (bh_ > 0.5))
            boxes = boxes[keep]

        # Class masks + full_obj flag:
        #   crowdhuman / hardneg / distractor -> full_obj=1.0, cls_mask=[1, 1]
        #   exdark_people -> body only (cls_mask=[1, 0], full_obj=0.0 so we don't suppress unlabeled heads)
        #   wider/ufdd -> head only (cls_mask=[0, 1], full_obj=0.0 so we don't suppress unlabeled bodies)
        if src.startswith("crowdhuman") or src in ("exdark_hardneg", "ufdd_distractor", "hardneg_val"):
            cls_mask = np.array([1.0, 1.0], dtype=np.float32)
            full_obj = 1.0
        elif src == "exdark_people":
            cls_mask = np.array([1.0, 0.0], dtype=np.float32)
            full_obj = 0.0
        else:
            cls_mask = np.array([0.0, 1.0], dtype=np.float32)
            full_obj = 0.0
        if "cls_mask" in r:  # V2.3: WIDER with teacher body pseudo-labels trains the body class too
            cls_mask = np.array(r["cls_mask"], dtype=np.float32)
        if "full_obj" in r:  # V2.4: COCO people / no-people images are fully labelled (build_v2_4_jsonl.py)
            full_obj = float(r["full_obj"])

        tensor = torch.from_numpy(np.ascontiguousarray(img_lb)).permute(2, 0, 1)  # uint8; to_gpu_img() normalises
        return (tensor, torch.from_numpy(boxes), torch.from_numpy(cls_mask), full_obj, float(r.get("weight", 1.0)), src,
                torch.from_numpy(aux), has_depth + CLOSE_DARK_FLAG if dark else has_depth)


def parse_kv(spec):
    """'a=1,b=2.5' -> {'a': 1.0, 'b': 2.5}"""
    out = {}
    for item in filter(None, (x.strip() for x in spec.split(","))):
        k, v = item.split("=")
        out[k.strip()] = float(v)
    return out


def record_sources(ds):
    """source string of every record (list-of-dicts or CompactRecs)."""
    if isinstance(ds.recs, CompactRecs):
        return [ds.recs.src_names[c] for c in ds.recs.src_code.tolist()]
    return [r["source"] for r in ds.recs]


def source_mix(sources, weights=None, shares=None):
    """V2.6 per-record sampling weight of each source from --source-weights (multiplier by source, unlisted = 1; with
    --epoch-size auto the weight = passes per epoch) or --source-share (target share of the epoch by source; every source present
    must be listed, 0 drops one; weight = share / count). Returns (names [S] sorted, record -> source index [N], weight [S], count [S])."""
    names, src_idx, counts = np.unique(np.array(sources, dtype=object), return_inverse=True, return_counts=True)
    names = [str(k) for k in names]
    given = shares if shares is not None else weights
    unknown = sorted(set(given) - set(names))
    if unknown:
        raise SystemExit(f"source mix: unknown source(s) {unknown}; sources in the data: {names}")
    if shares is not None:
        missing = sorted(set(names) - set(shares))
        if missing:
            raise SystemExit(f"--source-share must list every source; missing {missing} (give 0 to drop one)")
        w = np.array([shares[k] / c for k, c in zip(names, counts)], dtype=np.float64)
    else:
        w = np.array([weights.get(k, 1.0) for k in names], dtype=np.float64)
    if (w < 0).any() or (w * counts).sum() <= 0:
        raise SystemExit("source mix: weights must be >= 0 and not all 0")
    return names, src_idx.reshape(-1).astype(np.int64), w, counts.astype(np.int64)


class SourceWeightedSampler(torch.utils.data.Sampler):
    """V2.6 --source-weights / --source-share: epoch_size indices per epoch from an own torch.Generator re-seeded from (seed, epoch)
    at each epoch (set_epoch): resume-safe (same epoch -> same indices), never touches the global python / numpy / torch RNG.
      stratified (default): source s gets exactly take[s] = epoch_size * share_s indices (largest remainder) = floor(take/n_s) full
        shuffled passes + a random subset without replacement for the rest; the whole epoch is then shuffled.
      replacement: epoch_size multinomial draws with replacement, P(record) ~ weight of its source (take[s] = expected count)."""
    def __init__(self, src_idx, w_src, epoch_size, seed=0, mode="stratified"):
        assert mode in ("stratified", "replacement"), mode
        src_idx = np.asarray(src_idx, dtype=np.int64)
        w_src = np.asarray(w_src, dtype=np.float64)
        cnt = np.bincount(src_idx, minlength=len(w_src))
        self.n, self.seed, self.epoch, self.mode = int(epoch_size), int(seed), 0, mode
        mass = w_src * cnt
        exp = self.n * mass / mass.sum()
        take = np.floor(exp).astype(np.int64)
        rest = self.n - int(take.sum())
        assert 0 <= rest <= len(take), (rest, exp)
        take[np.argsort(take - exp, kind="stable")[:rest]] += 1  # largest fractional parts first
        self.take = take
        if mode == "replacement":
            self.w = torch.as_tensor(w_src[src_idx])
        else:
            order = np.argsort(src_idx, kind="stable")
            self.groups = [torch.as_tensor(g) for g in np.split(order, np.cumsum(cnt)[:-1])]

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.n

    def indices(self):
        g = torch.Generator()
        g.manual_seed(self.seed * 1_000_003 + self.epoch)
        if self.mode == "replacement":
            return torch.multinomial(self.w, self.n, replacement=True, generator=g)
        parts = []
        for grp, t in zip(self.groups, self.take.tolist()):
            q, r = divmod(t, len(grp)) if len(grp) else (0, 0)
            parts += [grp[torch.randperm(len(grp), generator=g)] for _ in range(q)]
            if r:
                parts.append(grp[torch.randperm(len(grp), generator=g)[:r]])
        idx = torch.cat(parts)
        return idx[torch.randperm(len(idx), generator=g)]

    def __iter__(self):
        return iter(self.indices().tolist())


def collate_fn(batch):
    return (
        torch.stack([b[0] for b in batch]),
        [b[1] for b in batch],
        torch.stack([b[2] for b in batch]),
        torch.tensor([b[3] for b in batch], dtype=torch.float32),
        torch.tensor([b[4] for b in batch], dtype=torch.float32),
        [b[5] for b in batch],
        torch.stack([b[6] for b in batch]),
        torch.tensor([b[7] for b in batch], dtype=torch.float32),
    )


def split_aux(aux, device):
    """aux uint8 [B,2,H,W] -> (valid [B,1,H,W], disparity [B,1,H,W] in [0,1])."""
    aux = aux.to(device, non_blocking=True).float()
    return aux[:, 0:1], aux[:, 1:2] / 255.0


def to_gpu_img(x, device):
    """uint8 [B,3,H,W] -> float [0,1] on device. Batches cross shm / pinned memory / PCIe as uint8 (4x smaller)."""
    return x.to(device, non_blocking=True).float().div_(255.0)


def box_mean_radius(r_map_hw, gt):
    """Mean CoC radius inside each GT box via integral image. r_map_hw [H,W], gt [G,>=4] -> [G]."""
    H, W = r_map_hw.shape
    ii = F.pad(r_map_hw.double().cumsum(0).cumsum(1), (1, 0, 1, 0))
    x1 = gt[:, 0].floor().long().clamp(0, W - 1)
    y1 = gt[:, 1].floor().long().clamp(0, H - 1)
    x2 = torch.maximum(gt[:, 2].ceil().long().clamp(1, W), x1 + 1)
    y2 = torch.maximum(gt[:, 3].ceil().long().clamp(1, H), y1 + 1)
    s = ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1]
    return (s / ((x2 - x1) * (y2 - y1)).double()).float()


# ---------------------------------------------------------------------------
# 3. YOLOX Anchor Grid & Partial-Label-Safe Loss (Obj BCE + Cls BCE + GIoU)
# ---------------------------------------------------------------------------
def build_anchors(device):
    gx_l, gy_l, st_l = [], [], []
    for stride, gw, gh in [(8, 40, 32), (16, 20, 16), (32, 10, 8)]:
        gy, gx = torch.meshgrid(torch.arange(gh, device=device), torch.arange(gw, device=device), indexing="ij")
        gx_l.append(gx.reshape(-1).float())
        gy_l.append(gy.reshape(-1).float())
        st_l.append(torch.full((gh * gw,), float(stride), device=device))
    gx, gy, st = torch.cat(gx_l), torch.cat(gy_l), torch.cat(st_l)
    ax, ay = (gx + 0.5) * st, (gy + 0.5) * st
    return gx, gy, ax, ay, st


def decode_yolox_boxes(pred_reg, ax, ay, st):
    """pred_reg: [..., 4] = [dx, dy, log(w/s), log(h/s)]"""
    dx = pred_reg[..., 0].clamp(-3.0, 3.0)
    dy = pred_reg[..., 1].clamp(-3.0, 3.0)
    tw = pred_reg[..., 2].clamp(-4.0, 4.5)
    th = pred_reg[..., 3].clamp(-4.0, 4.5)
    off = (GRID_OFF - 0.5) * st            # ax = (g + 0.5) * st -> (g + GRID_OFF + dx) * st; 0 in legacy (bit-exact)
    cx = ax + dx * st + off
    cy = ay + dy * st + off
    bw = torch.exp(tw) * st
    bh = torch.exp(th) * st
    return torch.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], dim=-1)


def giou_loss(p, t):
    ix1, iy1 = torch.maximum(p[:, 0], t[:, 0]), torch.maximum(p[:, 1], t[:, 1])
    ix2, iy2 = torch.minimum(p[:, 2], t[:, 2]), torch.minimum(p[:, 3], t[:, 3])
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    ap = (p[:, 2] - p[:, 0]).clamp(min=0) * (p[:, 3] - p[:, 1]).clamp(min=0)
    at = (t[:, 2] - t[:, 0]).clamp(min=0) * (t[:, 3] - t[:, 1]).clamp(min=0)
    union = ap + at - inter + 1e-6
    iou = inter / union
    cx1, cy1 = torch.minimum(p[:, 0], t[:, 0]), torch.minimum(p[:, 1], t[:, 1])
    cx2, cy2 = torch.maximum(p[:, 2], t[:, 2]), torch.maximum(p[:, 3], t[:, 3])
    c_area = (cx2 - cx1).clamp(min=0) * (cy2 - cy1).clamp(min=0) + 1e-6
    return 1.0 - (iou - (c_area - union) / c_area)


def box_mean_radius_batched(r_map, gt):
    """Batched box_mean_radius. r_map [B,H,W], gt [B,G,>=4] -> [B,G] (same integral-image maths)."""
    B, H, W = r_map.shape
    ii = F.pad(r_map.double().cumsum(1).cumsum(2), (1, 0, 1, 0)).view(B, -1)
    x1 = gt[..., 0].floor().long().clamp(0, W - 1)
    y1 = gt[..., 1].floor().long().clamp(0, H - 1)
    x2 = torch.maximum(gt[..., 2].ceil().long().clamp(1, W), x1 + 1)
    y2 = torch.maximum(gt[..., 3].ceil().long().clamp(1, H), y1 + 1)
    at = lambda y, x: ii.gather(1, y * (W + 1) + x)
    s = at(y2, x2) - at(y1, x2) - at(y2, x1) + at(y1, x1)
    return (s / ((x2 - x1) * (y2 - y1)).double()).float()


def pad_boxes(boxes_list, device):
    """list of [Gi,5] CPU tensors -> gt [B,G,5] on device + valid mask [B,G] (G = max Gi, >= 1)."""
    B = len(boxes_list)
    G = max(1, max(b.shape[0] if b.numel() else 0 for b in boxes_list))
    gt = torch.zeros((B, G, 5), dtype=torch.float32)
    gv = torch.zeros((B, G), dtype=torch.bool)
    for b, x in enumerate(boxes_list):
        if x.numel():
            gt[b, :len(x)] = x
            gv[b, :len(x)] = True
    return gt.to(device, non_blocking=True), gv.to(device, non_blocking=True)


def build_targets(boxes_list, full_obj, ax, ay, st, blur_map=None):
    """Whole-batch YOLOX target assignment ([B,N,G] tensors, no per-sample python loop / host syncs).
    Same rules as the former per-sample loop:
      - full-label images: every anchor is a valid obj sample; partial-label: only positives + 'far' anchors
      - GT whose mean CoC r_eff >= 3.5 px and min(w,h) < 1.3 r_eff is obliterated: dropped, its interior ignored
      - cls -1 boxes are ignore regions (crowd masks, unlabelled people found by a teacher): interior ignored
      - centre-prior (1.5 stride) & in-box & scale-range match, plus the nearest in-scale anchor forced per GT;
        anchor conflicts go to the smallest-area GT
      - partial-label far rule only when >= 1 GT survives; obliterated interiors re-ignored afterwards
    Returns tgt_obj [B,N], obj_valid [B,N], tgt_cls [B,N,2], pos_mask [B,N], tgt_xyxy [B,N,4]."""
    device = ax.device
    gt, gv = pad_boxes(boxes_list, device)
    B, G = gv.shape
    full = full_obj > 0.5
    x1, y1, x2, y2 = (gt[..., i][:, None, :] for i in range(4))          # [B,1,G]
    AX, AY, ST = ax[None, :, None], ay[None, :, None], st[None, :, None]  # [1,N,1]
    in_box = (AX >= x1) & (AX <= x2) & (AY >= y1) & (AY <= y2)            # [B,N,G]

    ign = gv & (gt[..., 4] < 0)                                           # cls -1: ignore regions (V2.2)
    real = gv & ~ign
    if blur_map is not None:
        r_eff = box_mean_radius_batched(blur_map[:, 0], gt)
        min_dim = torch.minimum(gt[..., 2] - gt[..., 0], gt[..., 3] - gt[..., 1])
        blur_max = blur_map.amax(dim=(1, 2, 3))
        oblit = real & (blur_max[:, None] >= 3.5) & (r_eff >= 3.5) & (min_dim < 1.3 * r_eff)
    else:
        oblit = torch.zeros_like(gv)
    in_ig = (in_box & (oblit | ign)[:, None, :]).any(dim=2)              # [B,N]
    keep = real & ~oblit                                                  # [B,G]
    has_gt = keep.any(dim=1)

    gw, gh = gt[..., 2] - gt[..., 0], gt[..., 3] - gt[..., 1]
    gsize = torch.maximum(gw, gh)[:, None, :]
    gcx, gcy = (0.5 * (gt[..., 0] + gt[..., 2]))[:, None, :], (0.5 * (gt[..., 1] + gt[..., 3]))[:, None, :]
    area = (gw * gh)[:, None, :]
    s_min = torch.where(st == 8, 0.0, torch.where(st == 16, 20.0, 56.0))[None, :, None]
    s_max = torch.where(st == 8, 44.0, torch.where(st == 16, 110.0, 9999.0))[None, :, None]

    dx, dy = (AX - gcx).abs(), (AY - gcy).abs()
    in_ctr = (dx <= 1.5 * ST) & (dy <= 1.5 * ST)
    in_scl = (gsize >= s_min) & (gsize <= s_max)
    match = in_box & in_ctr & in_scl & keep[:, None, :]
    dist2 = (AX - gcx) ** 2 + (AY - gcy) ** 2
    best_a = (dist2 + (~in_scl).float() * 1e9).argmin(dim=1)              # [B,G]
    match.scatter_(1, best_a[:, None, :], keep[:, None, :] | match.gather(1, best_a[:, None, :]))

    cost = torch.where(match, area, torch.full_like(dist2, 1e12))
    min_cost, best_g = cost.min(dim=2)                                    # [B,N]
    pos_mask = min_cost < 1e11
    tg = gt.gather(1, best_g[..., None].expand(-1, -1, 5))                # [B,N,5]
    tgt_xyxy = tg[..., :4] * pos_mask[..., None]
    tgt_obj = pos_mask.float()
    tgt_cls = F.one_hot(tg[..., 4].long().clamp(0, 1), 2).float() * pos_mask[..., None]

    obj_valid = (full[:, None] & ~in_ig) | pos_mask
    far = (((dx > 3.0 * gw[:, None, :].clamp(min=24.0)) | (dy > 4.0 * gh[:, None, :].clamp(min=24.0))) | ~keep[:, None, :]).all(dim=2)
    obj_valid = obj_valid | (far & (~full & has_gt)[:, None])
    obj_valid = obj_valid & ~(in_ig & ~pos_mask)
    return tgt_obj, obj_valid.float(), tgt_cls, pos_mask, tgt_xyxy


def build_targets_chunked(boxes_list, full_obj, ax, ay, st, blur_map=None, budget=6144):
    """build_targets over consecutive image chunks with (chunk images x max boxes per image) <= budget. Assignment is
    per image (padding rows never match), so the result is identical; peak memory of the [b,1680,G] temporaries is
    bounded (V2.2 ignore boxes push G to several hundred: a whole-batch call peaked at 4-5 GB)."""
    n = [b.shape[0] if b.numel() else 0 for b in boxes_list]
    outs, i = [], 0
    while i < len(n):
        j, g = i + 1, max(1, n[i])
        while j < len(n) and (j - i + 1) * max(g, n[j], 1) <= budget:
            g = max(g, n[j])
            j += 1
        outs.append(build_targets(boxes_list[i:j], full_obj[i:j], ax, ay, st, None if blur_map is None else blur_map[i:j]))
        i = j
    return tuple(torch.cat(t) for t in zip(*outs)) if len(outs) > 1 else outs[0]


def compute_yolox_loss(preds, boxes_list, cls_masks, full_obj, weights, ax, ay, st, blur_map=None,
                       obj_iou_floor=None, obj_iou_pow=1.0, obj_iou_sat=1.0, rep_gt_w=0.0, rep_box_w=0.0,
                       reg_hinge=2.8, obj_hinge=None, neg_obj_w=1.0, stats=None):
    """preds: [B, 1680, 7] = [dx, dy, log(w/s), log(h/s), obj, body, head]; blur_map: per-pixel CoC radius [B,1,H,W]
    V2.5 (defaults = V2.2 loss, same ops in the same order): obj_iou_floor -> positive obj target max(IoU, floor);
    rep_gt_w / rep_box_w -> Repulsion Loss (kd.repulsion_loss, its value in stats["rep"])."""
    pred_reg = preds[:, :, :4]
    pred_obj = preds[:, :, 4]
    pred_cls = preds[:, :, 5:7]
    tgt_obj, obj_valid, tgt_cls, pos_mask, tgt_xyxy = build_targets_chunked(boxes_list, full_obj, ax, ay, st, blur_map)

    num_pos = pos_mask.float().sum().clamp(min=1.0)
    pred_xyxy = None
    if obj_iou_floor is not None:  # V2.5/V2.11 --obj-iou-target
        pred_xyxy = decode_yolox_boxes(pred_reg, ax[None, :], ay[None, :], st[None, :])
        tgt_obj = KD.obj_iou_targets(tgt_obj, pos_mask, pred_xyxy, tgt_xyxy, obj_iou_floor, obj_iou_pow, obj_iou_sat)

    # 1. Objectness BCE (weighted slightly higher on hard negatives & full-label images)
    obj_bce = F.binary_cross_entropy_with_logits(pred_obj, tgt_obj, reduction="none")
    if neg_obj_w != 1.0:
        neg_w = torch.where(pos_mask, torch.ones_like(obj_bce), torch.full_like(obj_bce, float(neg_obj_w)))
        loss_obj = (obj_bce * obj_valid * neg_w * weights[:, None]).sum() / num_pos
    else:
        loss_obj = (obj_bce * obj_valid * weights[:, None]).sum() / num_pos

    # 2. Classification BCE on positive anchors (masked by dataset's labeled classes)
    if pos_mask.any():
        cls_bce = F.binary_cross_entropy_with_logits(pred_cls, tgt_cls, reduction="none")
        pos_w = pos_mask.float()[:, :, None] * cls_masks[:, None, :] * weights[:, None, None]
        loss_cls = (cls_bce * pos_w).sum() / num_pos

        if pred_xyxy is None:
            pred_xyxy = decode_yolox_boxes(pred_reg, ax[None, :], ay[None, :], st[None, :])
        loss_box = giou_loss(pred_xyxy[pos_mask], tgt_xyxy[pos_mask]).mean() * 3.0
    else:
        loss_cls = pred_cls.sum() * 0.0
        loss_box = pred_reg.sum() * 0.0

    # Output range hinge on all 7 channels: the stock output is ONE per-tensor UINT8 [7,1680] (scale 0.0227, zp 125
    # -> [-2.84, +2.95]); logits/regression beyond it are clipped on device or wreck PTQ resolution. Normalised by
    # num_pos like the BCE terms so it actually balances them: background obj logit settles at ~-3.03 (a mean-normalised
    # hinge would be ~1e4x weaker and let logits drift to -9 .. -10).
    # V2.3 (--fw-contract): obj/cls are exported behind a Sigmoid ([0,1]), so only the 4 regression channels are clamped.
    # V2.9 (--obj-hinge 6.0): match stock 2nd's pre-sigmoid LUT dynamic range (~0.047*128 = 6.0) on obj/cls while
    # keeping reg clamped at ±2.8, eliminating the FP=0.004 positive score-margin compression without V2.3 ±34 drift.
    if obj_hinge is not None or reg_hinge != 2.8:
        oh = float(obj_hinge) if obj_hinge is not None else 2.8
        loss_reg = 0.1 * (
            F.relu(preds[..., :4].float().abs() - float(reg_hinge)).pow(2).sum()
            + (F.relu(preds[..., 4:].float().abs() - oh).pow(2).sum() if (HINGE_ALL or obj_hinge is not None) else 0.0)
        ) / num_pos
    else:
        loss_reg = 0.1 * F.relu((preds if HINGE_ALL else preds[..., :4]).float().abs() - 2.8).pow(2).sum() / num_pos

    total = loss_obj + loss_cls + loss_box + loss_reg
    if (rep_gt_w > 0 or rep_box_w > 0) and bool(pos_mask.any()):  # V2.5 Repulsion Loss
        gt, gv = pad_boxes(boxes_list, preds.device)
        rep = KD.repulsion_loss(pred_xyxy, pos_mask, tgt_xyxy, tgt_cls, gt, gv & (gt[..., 4] >= 0), rep_gt_w, rep_box_w, num_pos)
        total = total + rep
        if stats is not None:
            stats["rep"] = float(rep.item())
    return total, float(loss_obj.item()), float(loss_cls.item()), float(loss_box.item())


# ---------------------------------------------------------------------------
# 4. Evaluation: AP@0.5 + Recall/Prec (All vs Foreground >=16px) + HardNeg FP/img
# ---------------------------------------------------------------------------
def decode_and_nms(pred_single, ax, ay, st, cls_id, score_thr=0.10, iou_thr=0.50):
    scores = torch.sigmoid(pred_single[:, 4]) * torch.sigmoid(pred_single[:, 5 + cls_id])
    keep = scores >= score_thr
    if not keep.any():
        return torch.zeros((0, 5), device=pred_single.device)
    sc = scores[keep]
    boxes = decode_yolox_boxes(pred_single[keep, :4], ax[keep], ay[keep], st[keep])
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, 320)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, 256)
    order = sc.argsort(descending=True)[:200]
    picked = []
    while order.numel() > 0:
        i = order[0]
        picked.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        b0, br = boxes[i], boxes[rest]
        ix1, iy1 = torch.maximum(b0[0], br[:, 0]), torch.maximum(b0[1], br[:, 1])
        ix2, iy2 = torch.minimum(b0[2], br[:, 2]), torch.minimum(b0[3], br[:, 3])
        inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
        a0 = (b0[2] - b0[0]).clamp(min=0) * (b0[3] - b0[1]).clamp(min=0)
        ar = (br[:, 2] - br[:, 0]).clamp(min=0) * (br[:, 3] - br[:, 1]).clamp(min=0)
        iou = inter / (a0 + ar - inter + 1e-6)
        order = rest[iou <= iou_thr]
    idx = torch.stack(picked)
    return torch.cat([boxes[idx], sc[idx, None]], dim=-1)


def content_rect(mask):
    """(x0, y0, x1, y1) of the image content inside the letterbox, from the uint8 content mask [256,320] (aux[0])."""
    ys, xs = torch.nonzero(mask.any(dim=1)).flatten(), torch.nonzero(mask.any(dim=0)).flatten()
    if len(ys) == 0:
        return 0.0, 0.0, 320.0, 256.0
    return float(xs[0]), float(ys[0]), float(xs[-1]) + 1.0, float(ys[-1]) + 1.0


def face_to_head_gt(gt, rect=(0.0, 0.0, 320.0, 256.0)):
    """Eval-side copy of the training face->head expansion (w x1.28, h x1.33) in letterboxed 320x256 coords, so face
    sets (UFDD / DarkFace) are scored against the box definition the head class is trained on. Clipped to the image
    content rect (training clips to the image, not to the letterbox canvas)."""
    g = gt.clone()
    bw, bh = gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1]
    g[:, 0] = (gt[:, 0] - 0.14 * bw).clamp(min=rect[0])
    g[:, 1] = (gt[:, 1] - 0.25 * bh).clamp(min=rect[1])
    g[:, 2] = (gt[:, 2] + 0.14 * bw).clamp(max=rect[2])
    g[:, 3] = (gt[:, 3] + 0.08 * bh).clamp(max=rect[3])
    return g


@torch.no_grad()
def eval_suite(model, loader, gpu_aug, ax, ay, st, device, cls_id, source_filter, bokeh_mode="none", min_size=0.0, op_thr=0.35,
               gt_expand=False):
    model.eval()
    all_scores, all_tp = [], []
    tp_op, fp_op, total_gt = 0, 0, 0
    for imgs, boxes_list, _, _, _, srcs, aux, has_depth in loader:
        imgs = to_gpu_img(imgs, device)
        if bokeh_mode == "none":
            imgs = gpu_aug.nv12_subsample(imgs)
        else:
            valid, disp = split_aux(aux, device)
            if bokeh_mode == "heavy":
                imgs = gpu_aug.apply_eval_uniform(imgs, valid, 6.5, blades=0, ring=0.25)
            elif bokeh_mode == "mild":
                imgs = gpu_aug.apply_eval_uniform(imgs, valid, 1.6, blades=8, ring=0.08)
            elif bokeh_mode == "depth_bg":
                imgs, _ = gpu_aug.apply_eval_depth_bgfocus(imgs, valid, disp, has_depth.to(device))
            else:
                raise ValueError(bokeh_mode)
        preds = model(imgs)
        for b in range(imgs.shape[0]):
            if srcs[b] != source_filter:
                continue
            gt = boxes_list[b].to(device)
            gt = gt[gt[:, 4].long() == cls_id]
            if min_size > 0 and len(gt):
                gsize = torch.maximum(gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1])
                gt = gt[gsize >= min_size]
            if len(gt) == 0:
                continue
            if gt_expand:
                gt = face_to_head_gt(gt, content_rect(aux[b, 0]))
            total_gt += len(gt)
            det = decode_and_nms(preds[b], ax, ay, st, cls_id, score_thr=0.05, iou_thr=0.50)
            if min_size > 0 and len(det):
                dsize = torch.maximum(det[:, 2] - det[:, 0], det[:, 3] - det[:, 1])
                det = det[dsize >= min_size * 0.75]
            matched = torch.zeros(len(gt), dtype=torch.bool, device=device)
            for d in det:
                ix1, iy1 = torch.maximum(d[0], gt[:, 0]), torch.maximum(d[1], gt[:, 1])
                ix2, iy2 = torch.minimum(d[2], gt[:, 2]), torch.minimum(d[3], gt[:, 3])
                inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
                ad = (d[2] - d[0]).clamp(min=0) * (d[3] - d[1]).clamp(min=0)
                ag = (gt[:, 2] - gt[:, 0]).clamp(min=0) * (gt[:, 3] - gt[:, 1]).clamp(min=0)
                ious = torch.where(matched, torch.zeros_like(inter), inter / (ad + ag - inter + 1e-6))
                best_iou, best_j = ious.max(dim=0)
                is_tp = bool(best_iou >= 0.50)
                if is_tp:
                    matched[best_j] = True
                sc = float(d[4].item())
                all_scores.append(sc)
                all_tp.append(1.0 if is_tp else 0.0)
                if sc >= op_thr:
                    if is_tp:
                        tp_op += 1
                    else:
                        fp_op += 1
    if total_gt == 0 or not all_scores:
        return 0.0, 0.0, 0.0
    order = np.argsort(-np.array(all_scores))
    tp_cum = np.cumsum(np.array(all_tp)[order])
    fp_cum = np.cumsum(1.0 - np.array(all_tp)[order])
    rec_c = tp_cum / total_gt
    prec_c = tp_cum / np.maximum(tp_cum + fp_cum, 1e-8)
    # 101-point COCO AP@0.5
    ap = 0.0
    for thr in np.linspace(0.0, 1.0, 101):
        m = rec_c >= thr
        ap += float(prec_c[m].max()) if m.any() else 0.0
    ap /= 101.0
    rec = tp_op / total_gt
    prec = tp_op / max(tp_op + fp_op, 1)
    return ap, rec, prec


@torch.no_grad()
def hardneg_scores(model, loader, gpu_aug, ax, ay, st, device, source_filter="hardneg_val"):
    """All detection scores (>= 0.05, after NMS) on person-free hard-negative images: (body scores, head scores, n_imgs).
    Every one is a false positive; the operating threshold is set where they total 0.10 per image."""
    model.eval()
    sb, sh, n = [], [], 0
    for imgs, _, _, _, _, srcs, _, _ in loader:
        preds = model(gpu_aug.nv12_subsample(to_gpu_img(imgs, device)))
        for b in range(imgs.shape[0]):
            if srcs[b] != source_filter:
                continue
            n += 1
            sb.append(decode_and_nms(preds[b], ax, ay, st, 0, score_thr=0.05)[:, 4].float().cpu().numpy())
            sh.append(decode_and_nms(preds[b], ax, ay, st, 1, score_thr=0.05)[:, 4].float().cpu().numpy())
    cat = lambda x: np.concatenate(x) if x else np.zeros(0)
    return cat(sb), cat(sh), n


def thr_at_fp(scores, n_imgs, fp_per_img=0.10):
    """Lowest threshold whose hard-negative false positives are <= fp_per_img per image."""
    assert n_imgs > 0, "no hardneg_val images in the extra eval jsonl: operating threshold undefined"
    k = int(fp_per_img * n_imgs)
    s = np.sort(scores)[::-1]
    return float(s[k]) + 1e-6 if len(s) > k else 0.05


@torch.no_grad()
def output_range(model, loader, device, max_batches=2):
    """PTQ readiness: max |value| per channel group and fraction outside the stock UINT8 range [-2.84, +2.95]."""
    model.eval()
    mx, out, n = torch.zeros(3, device=device), 0, 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        p = model(GpuCameraAug.nv12_subsample(to_gpu_img(batch[0], device))).float()
        mx = torch.maximum(mx, torch.stack([p[..., :4].abs().max(), p[..., 4].abs().max(), p[..., 5:].abs().max()]))
        q = p if HINGE_ALL else p[..., :4]  # V2.3: obj/cls leave the NPU as sigmoid probabilities
        out += int(((q < -2.84) | (q > 2.95)).sum())
        n += q.numel()
    return mx.tolist(), out / max(n, 1)


# ---------------------------------------------------------------------------
# 4b. Fast in-training eval (run_eval_block): the metrics of hardneg_scores + 9 x eval_suite + output_range, bit for bit,
#     in 3 loader passes (val: NV12 + 3 bokeh modes on the same batch, UFDD: its 3 sources, extra: HardNeg + DarkFace).
#     decode_and_nms's elementwise part runs batched on the GPU (same per-element ops), then sort / greedy NMS / greedy
#     matching run on the CPU from one transfer per batch (the old path synced the GPU once per NMS pick and per det).
# ---------------------------------------------------------------------------
def make_eval_loader(ds, bs):
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_fn)


def _iou_np(a, b):
    """Pairwise IoU [len(a), len(b)] of float32 xyxy boxes, in the float32 op order of decode_and_nms / eval_suite."""
    z = np.float32(0.0)
    inter = (np.maximum(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), z)
             * np.maximum(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), z))
    aa = np.maximum(a[:, 2] - a[:, 0], z) * np.maximum(a[:, 3] - a[:, 1], z)
    ab = np.maximum(b[:, 2] - b[:, 0], z) * np.maximum(b[:, 3] - b[:, 1], z)
    return inter / (aa[:, None] + ab[None, :] - inter + np.float32(1e-6))


def _batch_cands(preds, ax, ay, st, cls_ids=(0, 1), score_thr=0.05):
    """decode_and_nms's elementwise part for a whole batch -> numpy: clamped boxes [B,N,4], {cls: (scores, keep) [B,N]}."""
    boxes = decode_yolox_boxes(preds[..., :4], ax, ay, st)
    boxes[..., [0, 2]] = boxes[..., [0, 2]].clamp(0, 320)
    boxes[..., [1, 3]] = boxes[..., [1, 3]].clamp(0, 256)
    sk = {}
    for c in cls_ids:
        s = torch.sigmoid(preds[..., 4]) * torch.sigmoid(preds[..., 5 + c])
        sk[c] = (s, s >= score_thr)
    return boxes.cpu().numpy(), {c: (s.cpu().numpy(), k.cpu().numpy()) for c, (s, k) in sk.items()}


def _nms_np(sc, boxes, device, iou_thr=0.50):
    """decode_and_nms's top-200 sort + greedy NMS (suppress IoU > thr) on one image's candidates -> det [M,5] float32."""
    if len(sc) == 0:
        return np.zeros((0, 5), np.float32)
    if np.isnan(sc).any() or len(np.unique(sc)) < len(sc):  # ties: their order is the CUDA sort's -> run that very sort
        order = torch.from_numpy(sc).to(device).argsort(descending=True)[:200].cpu().numpy()
    else:  # all scores distinct: the descending order is unique
        order = np.argsort(-sc, kind="stable")[:200]
    sc, boxes = sc[order], boxes[order]
    ok = _iou_np(boxes, boxes) <= iou_thr
    alive, picked = np.ones(len(order), bool), []
    for i in range(len(order)):
        if alive[i]:
            picked.append(i)
            alive[i + 1:] &= ok[i, i + 1:]
    return np.concatenate([boxes[picked], sc[picked, None]], axis=1)


def _match_np(det, gt):
    """eval_suite's greedy matching in score order: det is TP if its best still-unmatched GT (first max) has IoU >= 0.5."""
    tp = np.zeros(len(det), bool)
    if len(det) == 0:
        return tp
    iou = _iou_np(det, gt)
    matched = np.zeros(len(gt), bool)
    for i in np.flatnonzero((iou >= 0.50).any(axis=1)):  # rows without any IoU >= 0.5 are FP whatever is matched
        row = np.where(matched, np.float32(0.0), iou[i])
        j = int(row.argmax())
        if row[j] >= 0.50:
            tp[i] = matched[j] = True
    return tp


class _EvalAcc:
    """One eval_suite setting (class, min_size, gt_expand): per-det scores / TP flags; op_thr is applied in result()."""
    def __init__(self, cls_id, min_size=0.0, gt_expand=False):
        self.cls_id, self.min_size, self.gt_expand = cls_id, min_size, gt_expand
        self.scores, self.tps, self.total_gt = [], [], 0

    def add(self, boxes, mask, det_fn):
        gt = boxes[boxes[:, 4].long() == self.cls_id]
        if self.min_size > 0 and len(gt):
            gt = gt[torch.maximum(gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1]) >= self.min_size]
        if len(gt) == 0:
            return
        if self.gt_expand:
            gt = face_to_head_gt(gt, content_rect(mask))
        self.total_gt += len(gt)
        det = det_fn()
        if self.min_size > 0 and len(det):
            det = det[np.maximum(det[:, 2] - det[:, 0], det[:, 3] - det[:, 1]) >= self.min_size * 0.75]
        self.scores.append(det[:, 4])
        self.tps.append(_match_np(det[:, :4], gt[:, :4].numpy()))

    def result(self, op_thr):
        n_det = sum(len(s) for s in self.scores)
        if self.total_gt == 0 or n_det == 0:
            return 0.0, 0.0, 0.0
        scores = np.concatenate(self.scores).astype(np.float64)  # == float(d[4].item())
        tp = np.concatenate(self.tps)
        at_op = scores >= op_thr
        tp_op, fp_op = int((at_op & tp).sum()), int((at_op & ~tp).sum())
        all_tp = tp.astype(np.float64)
        order = np.argsort(-scores)
        tp_cum = np.cumsum(all_tp[order])
        fp_cum = np.cumsum(1.0 - all_tp[order])
        rec_c = tp_cum / self.total_gt
        prec_c = tp_cum / np.maximum(tp_cum + fp_cum, 1e-8)
        ap = 0.0
        for thr in np.linspace(0.0, 1.0, 101):
            m = rec_c >= thr
            ap += float(prec_c[m].max()) if m.any() else 0.0
        ap /= 101.0
        return ap, tp_op / self.total_gt, tp_op / max(tp_op + fp_op, 1)


@torch.no_grad()
def run_eval_block(model, val_ld, ufdd_ld, extra_ld, gpu_aug, ax, ay, st, device, timer=None):
    """Every metric of the in-training eval (+ score) as a dict; same values as the per-call functions above."""
    model.eval()
    timer = timer or (lambda name, fn: fn())

    def nms(bx, sk, b, c):
        s, k = sk[c]
        idx = np.flatnonzero(k[b])
        return _nms_np(s[b][idx], bx[b][idx], device)

    def extra_pass():
        sb, sh, n_hn, df = [], [], 0, _EvalAcc(1, 12, True)
        for imgs, boxes_list, _, _, _, srcs, aux, _ in extra_ld:
            bx, sk = _batch_cands(model(gpu_aug.nv12_subsample(to_gpu_img(imgs, device))), ax, ay, st)
            for b, src in enumerate(srcs):
                if src == "hardneg_val":
                    n_hn += 1
                    sb.append(nms(bx, sk, b, 0)[:, 4])
                    sh.append(nms(bx, sk, b, 1)[:, 4])
                elif src == "darkface_val":
                    df.add(boxes_list[b], aux[b, 0], lambda: nms(bx, sk, b, 1))
        cat = lambda x: np.concatenate(x) if x else np.zeros(0)
        return cat(sb), cat(sh), n_hn, df

    def val_pass():
        acc = {"body": _EvalAcc(0, 16), "head": _EvalAcc(1, 12),
               "mild": _EvalAcc(1, 12), "heavy": _EvalAcc(1, 16), "depth_bg": _EvalAcc(1, 16)}
        mx, out, n = torch.zeros(3, device=device), 0, 0
        for i, (imgs, boxes_list, _, _, _, srcs, aux, has_depth) in enumerate(val_ld):
            sel = [b for b, s in enumerate(srcs) if s == "crowdhuman_val"]
            x = to_gpu_img(imgs, device)
            p = model(gpu_aug.nv12_subsample(x))
            if i < 2:  # output_range(max_batches=2): the same NV12 forward of the first 2 batches
                p = p.float()
                mx = torch.maximum(mx, torch.stack([p[..., :4].abs().max(), p[..., 4].abs().max(), p[..., 5:].abs().max()]))
                q = p if HINGE_ALL else p[..., :4]
                out += int(((q < -2.84) | (q > 2.95)).sum())
                n += q.numel()
            bx, sk = _batch_cands(p, ax, ay, st)
            for b in sel:
                acc["body"].add(boxes_list[b], aux[b, 0], lambda: nms(bx, sk, b, 0))
                acc["head"].add(boxes_list[b], aux[b, 0], lambda: nms(bx, sk, b, 1))
            valid, disp = split_aux(aux, device)
            for mode in ("mild", "heavy", "depth_bg"):
                if mode == "heavy":
                    xm = gpu_aug.apply_eval_uniform(x, valid, 6.5, blades=0, ring=0.25)
                elif mode == "mild":
                    xm = gpu_aug.apply_eval_uniform(x, valid, 1.6, blades=8, ring=0.08)
                else:
                    xm, _ = gpu_aug.apply_eval_depth_bgfocus(x, valid, disp, has_depth.to(device))
                bx, sk = _batch_cands(model(xm), ax, ay, st, (1,))
                for b in sel:
                    acc[mode].add(boxes_list[b], aux[b, 0], lambda: nms(bx, sk, b, 1))
        return acc, mx.tolist(), out / max(n, 1)

    def ufdd_pass():
        acc = {s: _EvalAcc(1, 12, True) for s in ("ufdd_focus", "ufdd_motion", "ufdd_illumination")}
        for imgs, boxes_list, _, _, _, srcs, aux, _ in ufdd_ld:
            bx, sk = _batch_cands(model(gpu_aug.nv12_subsample(to_gpu_img(imgs, device))), ax, ay, st, (1,))
            for b, src in enumerate(srcs):
                if src in acc:
                    acc[src].add(boxes_list[b], aux[b, 0], lambda: nms(bx, sk, b, 1))
        return acc

    hs_b, hs_h, n_hn, df = timer("extra", extra_pass)
    t_op = thr_at_fp(np.concatenate([hs_b, hs_h]), n_hn)
    fp_at = lambda t: (int((hs_b >= t).sum()) + int((hs_h >= t).sum())) / max(n_hn, 1)
    va, rng_mx, rng_out = timer("val", val_pass)
    uf = timer("ufdd", ufdd_pass)
    ap_b, rb, pb = va["body"].result(t_op)
    ap_h, rh, ph = va["head"].result(t_op)
    ap_uf, ruf, puf = uf["ufdd_focus"].result(t_op)
    ap_um, rum, _ = uf["ufdd_motion"].result(t_op)
    ap_ud, rud, pud = uf["ufdd_illumination"].result(t_op)
    ap_mb, rmb, _ = va["mild"].result(t_op)
    ap_hb, rhb, _ = va["heavy"].result(t_op)
    ap_db, rdb, _ = va["depth_bg"].result(t_op)
    ap_df, rdf, pdf = df.result(t_op)
    score = (0.20 * rb + 0.20 * rh + 0.18 * ruf + 0.10 * rud + 0.12 * rdf + 0.06 * rmb + 0.06 * rhb + 0.08 * rdb)
    return dict(t_op=t_op, n_hn=n_hn, fp35=fp_at(0.35), fp50=fp_at(0.50), ap_b=ap_b, rb=rb, pb=pb, ap_h=ap_h, rh=rh, ph=ph,
                ap_uf=ap_uf, ruf=ruf, puf=puf, ap_um=ap_um, rum=rum, ap_ud=ap_ud, rud=rud, pud=pud, ap_df=ap_df, rdf=rdf, pdf=pdf,
                ap_mb=ap_mb, rmb=rmb, ap_hb=ap_hb, rhb=rhb, ap_db=ap_db, rdb=rdb, rng_mx=rng_mx, rng_out=rng_out, score=score)


class ModelEMA:
    """EMA of weights + BN buffers; decay ramps as decay * (1 - exp(-updates / tau)) so the early EMA tracks the model."""
    def __init__(self, model, decay=0.999, tau=1000.0):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.tau, self.updates = decay, tau, 0
        self._pairs = None

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / self.tau))
        if self._pairs is None:  # state_dict tensors alias the live storage (load_state_dict / optim update in place)
            esd, msd = self.ema.state_dict(), model.state_dict()
            fk = [k for k, v in esd.items() if v.dtype.is_floating_point]
            ik = [k for k, v in esd.items() if not v.dtype.is_floating_point]
            self._pairs = ([esd[k] for k in fk], [msd[k].detach() for k in fk], [esd[k] for k in ik], [msd[k] for k in ik])
        ef, mf, ei, mi = self._pairs
        torch._foreach_mul_(ef, d)
        torch._foreach_add_(ef, mf, alpha=1.0 - d)
        if ei:
            torch._foreach_copy_(ei, mi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.expanduser("~/lumix-acuity/datasets/unified"))
    ap.add_argument("--out-dir", default=os.path.expanduser("~/lumix-acuity/runs/s5m2x_v2_1"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--warmup-epochs", type=float, default=3.0)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--resume", action="store_true", help="continue from <out-dir>/last.pt if present")
    ap.add_argument("--train-jsonl", default="train_v2_cached.jsonl", help="V2.2: train_v2_2_cached.jsonl (with ignore regions)")
    ap.add_argument("--extra-jsonl", default="eval_extra_v2_cached.jsonl", help="V2.2: eval_extra_v2_2_cached.jsonl (person-free HardNeg)")
    ap.add_argument("--closeup-head-max", type=float, default=0.40, help="close-up crops: max head height / crop height")
    ap.add_argument("--fw-contract", action="store_true", help="V2.3: train for the firmware decode contract (see FW_CONTRACT)")
    ap.add_argument("--close-crop-p", type=float, default=0.15, help="probability of an 85mm-style close-up crop (V2.2: 0.15)")
    ap.add_argument("--rot90-p", type=float, default=0.0, help="V2.4c: close-up crops rotated 90/270 deg (lying / sideways heads)")
    ap.add_argument("--rot-small-p", type=float, default=0.0, help="V2.4c: close-up crops rotated by up to +-rot-small-deg")
    ap.add_argument("--rot-small-deg", type=float, default=10.0)
    ap.add_argument("--close-dark-p", type=float, default=0.0,
                    help="V2.4c: close-up crops forced through the low-light/ISO aug (darker half of its gain range)")
    ap.add_argument("--eval-every", type=int, default=5, help="eval / best_v2.pt selection every N epochs (+ last epoch)")
    # V2.6 full-frame rotation (off by default = no extra RNG draw, bit-identical)
    ap.add_argument("--rot-full-p", type=float, default=0.0,
                    help="V2.6: rotate a training sample (image + disparity + all boxes) by one of --rot-full-angles")
    ap.add_argument("--rot-full-angles", default="90,180,270", help="counter-clockwise, multiples of 90 deg")
    # V2.6 source mix (off by default = shuffle=True over the dataset, bit-identical)
    ap.add_argument("--source-weights", default="", help="V2.6: per-record sampling weight by source, e.g. darkface_train=2,exdark_people=2"
                                                          " (unlisted sources 1); with --epoch-size auto = passes per epoch")
    ap.add_argument("--source-share", default="", help="V2.6: target epoch share by source (every source listed, any scale), converted to"
                                                        " weights from the source counts, e.g. coco_person=26.9,coco_neg=20.2,...")
    ap.add_argument("--epoch-size", "--source-epoch-size", dest="epoch_size", type=lambda v: v if v == "auto" else int(v), default=0,
                    help="V2.6: records per epoch with --source-weights/--source-share (0 = dataset size); 'auto' (--source-weights only):"
                         " sum(weight * count), i.e. unlisted (weight 1) sources exactly 1 pass / epoch, weight 2 sources exactly 2")
    ap.add_argument("--sampler-mode", choices=("stratified", "replacement"), default=None,
                    help="V2.6 source mix: stratified (default; per-source shuffled passes without replacement, exact counts) or"
                         " replacement (multinomial with replacement)")
    ap.add_argument("--sampler-seed", type=int, default=0, help="V2.6: seed of the source-mix sampler (indices depend on (seed, epoch) only)")
    ap.add_argument("--rot-full-at", choices=("src", "crop"), default="src",
                    help="src: rotate the source frame before flip / crops (crops keep the sensor aspect = camera held sideways"
                         " / upside down; uncropped samples become portrait); crop: rotate the final crop just before the letterbox")
    # V2.5 (all off by default = V2.4 behaviour)
    ap.add_argument("--compact-recs", action="store_true",
                    help="numpy-backed dataset records + gc.freeze() before the workers fork: same samples, far less RSS per worker")
    ap.add_argument("--gpu-jpeg", action="store_true",
                    help="optional, NOT bit-exact: JPEG decode (nvjpeg) + geometry on the GPU, workers only plan the sample (gpu_jpeg.py)")
    ap.add_argument("--width", type=float, default=1.0, help="backbone width (ShuffleNetV2 0.5/1.0/1.5/2.0x); != 1.0 = KD teacher only")
    ap.add_argument("--fp", type=int, default=64, help="PAN / head channels (64 = deploy contract; teacher e.g. 128)")
    ap.add_argument("--obj-iou-target", type=float, nargs="?", const=0.3, default=None, metavar="FLOOR",
                    help="positive obj target = max(detached IoU(pred, GT), FLOOR) (flag alone: FLOOR 0.3)")
    ap.add_argument("--obj-iou-pow", type=float, default=1.0, help="power on normalized IoU target (e.g. 0.35)")
    ap.add_argument("--obj-iou-sat", type=float, default=1.0, help="IoU saturation point -> 1.0 (e.g. 0.75)")
    ap.add_argument("--reg-hinge", type=float, default=2.8, metavar="LIM",
                    help="range hinge for regression channels [:4] (default 2.8; 2.2 improves UINT8 output precision)")
    ap.add_argument("--obj-hinge", type=float, default=None, metavar="LIM",
                    help="separate range hinge for obj/cls logits (e.g. 6.0 = stock pre-sigmoid LUT range); reg stays --reg-hinge")
    ap.add_argument("--neg-obj-w", type=float, default=1.0, metavar="W",
                    help="multiplier on negative-anchor objectness BCE (e.g. 1.25-2.0 for score margin)")
    ap.add_argument("--kd-teacher", default="", help="teacher ckpt (best_v2.pt -> 'model', last.pt -> 'ema'; arch read from the ckpt)")
    ap.add_argument("--kd-w", type=float, default=0.5, help="weight of the output KD terms (obj KL + cls KL + 3 x box GIoU)")
    ap.add_argument("--kd-box-thr", type=float, default=0.5, help="box KD on anchors with teacher obj prob above this")
    ap.add_argument("--kd-feat-w", type=float, default=0.0, help="CWD feature distillation on the head inputs (needs --kd-teacher)")
    ap.add_argument("--kd-same-batch", action="store_true", help="feed the same augmented batch to KD teacher (avoids blur/dark mismatch)")
    ap.add_argument("--kd-bg-w", type=float, default=0.0, help="dense all-anchor background obj KL weight in KD (e.g. 0.25)")
    ap.add_argument("--rep-gt-w", type=float, default=0.0, help="Repulsion Loss RepGT weight (paper: 0.5)")
    ap.add_argument("--rep-box-w", type=float, default=0.0, help="Repulsion Loss RepBox weight (paper: 0.5)")
    ap.add_argument("--arch", default="", choices=("",) + tuple(ARCH_PRESETS),
                    help="V2.7 preset (model_v2.ARCH_PRESETS: stock = stock 2nd-slot topology, c96 = widths 96/232/464); saved expanded")
    ap.add_argument("--widths", default="", help="V2.7: stage widths c2,c3,c4 (overrides --width and the preset's)")
    ap.add_argument("--s3", type=int, default=0, help="V2.7: stage3 ShuffleUnits (0 = 8)")
    ap.add_argument("--s4", type=int, default=0, help="V2.7: stage4 ShuffleUnits (0 = 4)")
    ap.add_argument("--prune-target", type=float, default=0.0,
                    help="V2.7 gradual magnitude pruning: final per-layer sparsity of model_v2.prunable_convs (e.g. 0.3 / 0.5); 0 = off")
    ap.add_argument("--prune-start-ep", type=int, default=5, help="V2.7: first epoch of the cubic sparsity ramp (after warmup)")
    ap.add_argument("--prune-end-ep", type=int, default=0,
                    help="V2.7: epoch at which the target is reached (0 = 75%% of --epochs); best_v2.pt is only selected from there on")
    ap.add_argument("--prune-every", type=int, default=0, help="V2.7: mask update interval in optimizer steps (0 = once per epoch)")
    ap.add_argument("--prune-dw", action="store_true", help="V2.7: prune the depthwise convs too (default dense; see model_v2.prunable_convs)")
    ap.add_argument("--init-ckpt", default="", help="fine-tune init ckpt (loads --init-key into model before training; ignored if --resume hits last.pt)")
    ap.add_argument("--init-key", default="ema", help="state_dict key to load from --init-ckpt (default ema, fallback model)")
    ap.add_argument("--qat", action="store_true", help="Per-tensor UINT8 fake-quant QAT (fold BN + CLE into frozen identity BN + weight/act STE)")
    ap.add_argument("--qat-cle-sweeps", type=int, default=20, help="CLE sweeps applied before QAT (0 = skip CLE)")
    args = ap.parse_args()
    contract = dict(FW_CONTRACT if args.fw_contract else LEGACY)
    set_contract(contract)
    print(f"decode contract: {contract}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    # V2.5 width/fp + V2.7 presets / widths / depths: saved in the ckpts ({} = deploy contract model, no "arch" key)
    arch = resolve_arch(args.arch, args.width, args.fp, [int(c) for c in args.widths.split(",")] if args.widths else None,
                        args.s3 or None, args.s4 or None)
    model = S5M2XShuffleYOLOX(num_classes=2, **arch).to(device)
    # V2.1/V2.2: the YOLOX prior -4.6 starts every obj/cls output outside the stock UINT8 range and lets the all-channel
    # hinge dominate early steps, so they start at the range edge (-2.8, p=0.057). V2.3 hinges regression only: -4.6.
    for m in model.modules():
        if hasattr(m, "obj_pred") and hasattr(m, "cls_pred"):
            nn.init.constant_(m.obj_pred.bias, contract["prior_bias"])
            nn.init.constant_(m.cls_pred.bias, contract["prior_bias"])
    n_p = sum(p.numel() for p in model.parameters())
    print(f"V2 Model: S5M2XShuffleYOLOX(2cls, fp={args.fp}{f', arch={arch}' if arch else ''}) | params={n_p:,} ({n_p/1e6:.2f}M) | device={device}", flush=True)
    last_path = os.path.join(args.out_dir, "last.pt")
    if args.init_ckpt and not (args.resume and os.path.exists(last_path)):
        ick = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        if ick.get("arch", {}) != arch:
            raise SystemExit(f"--init-ckpt: {args.init_ckpt} has arch {ick.get('arch', {})}, not {arch}")
        ikey = args.init_key if args.init_key in ick else "model"
        model.load_state_dict(ick[ikey])
        ic = ick.get("contract", LEGACY)
        gd = float(ic.get("grid_off", 0.5)) - float(contract["grid_off"])
        if abs(gd) > 1e-6:
            with torch.no_grad():
                for h in (model.head8, model.head16, model.head32):
                    h.reg_pred.bias[0:2] += gd
            print(f"INIT contract align: shifted reg_pred.bias[0:2] by {gd:+.2f} (init grid_off={ic.get('grid_off', 0.5)} -> {contract['grid_off']})", flush=True)
        print(f"INIT from {args.init_ckpt} [{ikey}] (ep={ick.get('epoch', '?')})", flush=True)
        del ick
    qat_mod = None
    if args.qat:
        import qat_fake as QAT
        qat_mod = QAT
        if not (args.resume and os.path.exists(last_path)):
            qdiff = QAT.fold_and_cle_into_identity_bn(model, cle_sweeps=args.qat_cle_sweeps)
            print(f"QAT init: folded BN + CLE(sweeps={args.qat_cle_sweeps}) into frozen identity BN (max_diff={qdiff:.2e})", flush=True)
        else:
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.weight.requires_grad_(False)
            QAT.freeze_bn_eval(model)

    train_ds = S5M2XDatasetV2(os.path.join(args.data_dir, args.train_jsonl), is_train=True, closeup_head_max=args.closeup_head_max,
                              topleft_p=contract["topleft_p"], close_crop_p=args.close_crop_p, rot90_p=args.rot90_p,
                              rot_small_p=args.rot_small_p, rot_small_deg=args.rot_small_deg, close_dark_p=args.close_dark_p,
                              compact=args.compact_recs, rot_full_p=args.rot_full_p,
                              rot_full_angles=tuple(int(a) for a in args.rot_full_angles.split(",")), rot_full_at=args.rot_full_at)
    if args.rot_full_p > 0:
        print(f"V2.6 full-frame rotation: p={args.rot_full_p} angles={args.rot_full_angles} (ccw) at={args.rot_full_at}", flush=True)
    print(f"close-up recipe: close_crop_p={args.close_crop_p} rot90_p={args.rot90_p} rot_small_p={args.rot_small_p} "
          f"(+-{args.rot_small_deg} deg) close_dark_p={args.close_dark_p}", flush=True)
    ea = contract["eval_align"]
    cr = args.compact_recs
    val_ds = S5M2XDatasetV2(os.path.join(args.data_dir, "val_v2_cached.jsonl"), is_train=False, max_items=1500, eval_align=ea, compact=cr)
    ufdd_ds = S5M2XDatasetV2(os.path.join(args.data_dir, "ufdd_v2_cached.jsonl"), is_train=False, with_depth=False, eval_align=ea, compact=cr)
    extra_ds = S5M2XDatasetV2(os.path.join(args.data_dir, args.extra_jsonl), is_train=False, with_depth=False, eval_align=ea, compact=cr)
    n_depth = sum(os.path.exists(depth_path_for(r["img"])) for r in train_ds.recs)
    print(f"depth maps: train {n_depth}/{len(train_ds)} (missing -> tilted-plane pseudo depth)", flush=True)

    if args.compact_recs:
        gc.collect()
        gc.freeze()  # everything alive now -> permanent generation: worker gc passes never write these objects' pages
    if args.gpu_jpeg and args.rot_full_p > 0:
        raise SystemExit("--gpu-jpeg (gpu_jpeg.plan_sample) does not implement --rot-full-p")
    if args.gpu_jpeg:
        import gpu_jpeg as GJ
        train_ds.gpu_jpeg = True  # __getitem__ -> GJ.plan_sample (same RNG draws), decoded + warped on the GPU per batch
        gj_collate = GJ.collate_plans
    sampler = None
    if args.source_weights or args.source_share:  # V2.6 source mix: own sampler + generator, global RNG untouched
        if args.source_weights and args.source_share:
            raise SystemExit("--source-weights and --source-share are exclusive")
        mix_names, src_idx, mix_w, mix_cnt = source_mix(record_sources(train_ds), weights=parse_kv(args.source_weights) if args.source_weights else None,
                                                        shares=parse_kv(args.source_share) if args.source_share else None)
        if args.epoch_size == "auto":
            if args.source_share:
                raise SystemExit("--epoch-size auto needs --source-weights (weight = passes per epoch)")
            ep_size = int(round(float((mix_w * mix_cnt).sum())))
        else:
            ep_size = args.epoch_size or len(train_ds)
        sampler = SourceWeightedSampler(src_idx, mix_w, ep_size, seed=args.sampler_seed, mode=args.sampler_mode or "stratified")
        mix_share = mix_w * mix_cnt / (mix_w * mix_cnt).sum()
        print(f"V2.6 source mix ({'share' if args.source_share else 'weights'}, {sampler.mode}): epoch_size={len(sampler)}"
              f"{' (auto)' if args.epoch_size == 'auto' else ''} of {len(train_ds)} records, sampler_seed={args.sampler_seed}", flush=True)
    elif args.epoch_size != 0 or args.sampler_mode:
        raise SystemExit("--epoch-size / --sampler-mode need --source-weights or --source-share")
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler, num_workers=args.workers,
                          pin_memory=True, persistent_workers=True, prefetch_factor=3,
                          collate_fn=gj_collate if args.gpu_jpeg else collate_fn, drop_last=True)
    val_ld, ufdd_ld, extra_ld = (make_eval_loader(d, args.batch_size) for d in (val_ds, ufdd_ds, extra_ds))

    gpu_aug = GpuCameraAug(device)
    _, _, ax, ay, st = build_anchors(device)
    teacher, feat_kd, s_hook, t_hook = None, None, None, None
    if args.kd_teacher:  # V2.5 distillation: teacher in eval mode on the clean batch, no grad
        rng_state = torch.get_rng_state()  # teacher / adapter init must not shift the student-side RNG stream
        tck = torch.load(args.kd_teacher, map_location="cpu", weights_only=False)
        tc = tck.get("contract", LEGACY)
        tkey = "ema" if "ema" in tck else "model"
        teacher = S5M2XShuffleYOLOX(num_classes=2, **tck.get("arch", {}))
        teacher.load_state_dict(tck[tkey])
        t_gd = float(tc.get("grid_off", 0.5)) - float(contract["grid_off"])
        if abs(t_gd) > 1e-6:
            with torch.no_grad():
                for h in (teacher.head8, teacher.head16, teacher.head32):
                    h.reg_pred.bias[0:2] += t_gd
            print(f"KD teacher contract align: shifted reg_pred.bias[0:2] by {t_gd:+.2f} (teacher grid_off={tc.get('grid_off', 0.5)} -> {contract['grid_off']})", flush=True)
        teacher = teacher.to(device).eval().requires_grad_(False)
        print(f"KD teacher: {args.kd_teacher} [{tkey}] arch={tck.get('arch', {})} params={sum(p.numel() for p in teacher.parameters()):,} "
              f"kd_w={args.kd_w} box_thr={args.kd_box_thr} feat_w={args.kd_feat_w}", flush=True)
        del tck
        if args.kd_feat_w > 0:  # 1x1 adapters train with the student (in the optimizer + schedule), never deployed
            feat_kd = KD.FeatKD(model.head8.reg_convs[0].dw.conv.in_channels, teacher.head8.reg_convs[0].dw.conv.in_channels).to(device)
        torch.set_rng_state(rng_state)
    elif args.kd_feat_w > 0:
        raise SystemExit("--kd-feat-w needs --kd-teacher")
    if args.obj_iou_target is not None or args.rep_gt_w > 0 or args.rep_box_w > 0 or args.obj_hinge is not None or args.reg_hinge != 2.8 or args.neg_obj_w != 1.0:
        print(f"V2.5/V2.11 loss: obj_iou={args.obj_iou_target}(pow={args.obj_iou_pow},sat={args.obj_iou_sat}) rep=({args.rep_gt_w},{args.rep_box_w}) reg_hinge={args.reg_hinge} obj_hinge={args.obj_hinge} neg_obj_w={args.neg_obj_w}", flush=True)
    loss_kw = {}
    if args.obj_iou_target is not None:
        loss_kw.update(obj_iou_floor=args.obj_iou_target, obj_iou_pow=args.obj_iou_pow, obj_iou_sat=args.obj_iou_sat)
    if args.reg_hinge != 2.8:
        loss_kw["reg_hinge"] = args.reg_hinge
    if args.obj_hinge is not None:
        loss_kw["obj_hinge"] = args.obj_hinge
    if args.neg_obj_w != 1.0:
        loss_kw["neg_obj_w"] = args.neg_obj_w
    if args.rep_gt_w > 0 or args.rep_box_w > 0:
        loss_kw.update(rep_gt_w=args.rep_gt_w, rep_box_w=args.rep_box_w)
    train_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(train_params if feat_kd is None else train_params + list(feat_kd.parameters()),
                            lr=args.lr, weight_decay=2e-4)
    # Per-iteration schedule: linear warmup -> cosine to 1% of base lr
    steps_per_ep = len(train_ld)
    total_it, warm_it = args.epochs * steps_per_ep, max(1, int(args.warmup_epochs * steps_per_ep))

    def lr_lambda(it):
        if it < warm_it:
            return (it + 1) / warm_it
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * (it - warm_it) / max(1, total_it - warm_it)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    ema = ModelEMA(model, decay=args.ema_decay, tau=float(warm_it))
    if qat_mod is not None:
        qinfo = qat_mod.attach_qat_u8(model)
        print(f"QAT hooks: weight_convs={qinfo['n_weight_convs']}, act_hooks={qinfo['n_act_hooks']} (EMA stays clean float32)", flush=True)
    if feat_kd is not None:
        s_hook, t_hook = KD.HeadInputs(model), KD.HeadInputs(teacher)  # after ModelEMA's deepcopy (no hooks in the EMA)
    pruner = None
    if args.prune_target > 0:  # V2.7 GMP (prune_gmp.py): cubic per-layer sparsity ramp over optimizer steps
        p_end = args.prune_end_ep or max(args.prune_start_ep, round(0.75 * args.epochs))
        if not 1 <= args.prune_start_ep <= p_end <= args.epochs:
            raise SystemExit(f"--prune-start-ep {args.prune_start_ep} / end {p_end} outside 1..{args.epochs}")
        pruner = PG.GMP(model, args.prune_target, (args.prune_start_ep - 1) * steps_per_ep, p_end * steps_per_ep,
                        args.prune_every or steps_per_ep, dw=args.prune_dw)
        print(f"V2.7 GMP: target {args.prune_target} on {len(pruner.names)} convs{' (incl. depthwise)' if args.prune_dw else ''}, epochs {args.prune_start_ep}..{p_end}, "
              f"update every {pruner.every} steps", flush=True)

    best_score, start_ep = -1.0, 1
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device)
        if ck.get("contract", LEGACY) != contract:
            raise SystemExit(f"--resume: {last_path} was trained with contract {ck.get('contract', LEGACY)}, not {contract}")
        if ck.get("arch", {}) != arch:
            raise SystemExit(f"--resume: {last_path} has arch {ck.get('arch', {})}, not {arch}")
        model.load_state_dict(ck["model"])
        if feat_kd is not None:
            feat_kd.load_state_dict(ck["feat_kd"])
        ema.ema.load_state_dict(ck["ema"])
        ema.updates = ck["ema_updates"]
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        if pruner is not None and "prune" in ck:
            pruner.load(ck["prune"])
        elif "prune" in ck:
            raise SystemExit(f"--resume: {last_path} is pruned (masks in 'prune'): pass the same --prune-* flags")
        elif pruner is not None:  # dense last.pt: the schedule starts from this step
            pruner.it = ck["epoch"] * steps_per_ep
        best_score, start_ep = ck["best_score"], ck["epoch"] + 1
        print(f"RESUMED from {last_path}: epoch {ck['epoch']} best={best_score:.4f}", flush=True)

    for ep in range(start_ep, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(ep)
            if ep == start_ep:  # realized mix of this epoch (the very indices the loader is about to draw), once per run
                got = np.bincount(src_idx[sampler.indices().numpy()], minlength=len(mix_names))
                print("V2.6 source mix, epoch %d: " % ep + " | ".join(
                    f"{k} n={c} target={100 * t:.2f}% got={100 * g / len(sampler):.2f}% ({g / c:.2f} passes)"
                    for k, c, t, g in zip(mix_names, mix_cnt, mix_share, got)), flush=True)
        model.train()
        if qat_mod is not None:
            qat_mod.freeze_bn_eval(model)
        t0 = time.time()
        sl, so, sc, sb, steps = 0.0, 0.0, 0.0, 0.0, 0
        skd, srep, kd_ev = 0.0, 0.0, []  # V2.5 (logged only when enabled)
        for imgs, boxes_list, cls_masks, full_obj, weights, _, aux, has_depth in train_ld:
            if args.gpu_jpeg:  # imgs is a GJ.PlanBatch: decode + warp on the GPU -> the same uint8 [B,3,256,320] / aux
                imgs, aux = GJ.render_batch(imgs, device)
            imgs = to_gpu_img(imgs, device)
            cls_masks = cls_masks.to(device, non_blocking=True)
            full_obj = full_obj.to(device, non_blocking=True)
            weights = weights.to(device, non_blocking=True)
            valid, disp = split_aux(aux, device)
            aug_kw = {}
            if args.close_dark_p > 0:  # V2.4c: strip the forced low-light flag from has_depth (see CLOSE_DARK_FLAG)
                forced = has_depth >= CLOSE_DARK_FLAG
                has_depth = has_depth - CLOSE_DARK_FLAG * forced.float()
                aug_kw["force_iso"] = forced.to(device, non_blocking=True)
            clean = imgs  # GpuCameraAug does not modify its input: the pre-degradation batch for the KD teacher
            imgs, blur_map = gpu_aug(imgs, valid, disp, has_depth.to(device, non_blocking=True),
                                     p_defocus=0.55, p_global=0.25, p_boost=0.6, p_motion=0.20, p_iso=0.45, p_vlog=0.25, **aug_kw)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                preds = model(imgs)
                stats = {} if loss_kw else None
                loss, lo, lc, lb = compute_yolox_loss(preds, boxes_list, cls_masks, full_obj, weights, ax, ay, st, blur_map=blur_map,
                                                      **loss_kw, **({"stats": stats} if loss_kw else {}))
                if teacher is not None:
                    if device.type == "cuda":
                        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        ev0.record()
                    with torch.no_grad():
                        t_in = imgs if args.kd_same_batch else GpuCameraAug.nv12_subsample(clean * valid)
                        t_preds = teacher(t_in)
                    kd_hinge = float(args.obj_hinge) if args.obj_hinge is not None else KD.HINGE
                    k_obj, k_cls, k_box = KD.kd_loss(preds, t_preds, ax, ay, st, decode_yolox_boxes, giou_loss,
                                                     args.kd_box_thr, hinge=kd_hinge, bg_w=args.kd_bg_w)
                    l_kd = args.kd_w * (k_obj + k_cls + k_box)
                    if feat_kd is not None:
                        l_kd = l_kd + args.kd_feat_w * feat_kd(s_hook.pop(), t_hook.pop())
                    if device.type == "cuda":
                        ev1.record()
                        kd_ev.append((ev0, ev1))
                    loss = loss + l_kd
                    skd += float(l_kd.item())
                if stats:
                    srep += stats.get("rep", 0.0)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if pruner is not None:
                pruner.step(model)  # V2.7: sparsity schedule + masks re-applied after the optimizer step
            ema.update(model)
            if pruner is not None:
                pruner.apply(ema.ema)

            sl += float(loss.item()); so += lo; sc += lc; sb += lb; steps += 1
        dt = time.time() - t0
        v25 = ""
        if teacher is not None or "rep_gt_w" in loss_kw:  # V2.5 terms, taken out of the rng residual
            kd_ms = sum(a.elapsed_time(b) for a, b in kd_ev) / max(len(kd_ev), 1) if kd_ev else 0.0  # elapsed_time syncs
            v25 = (f" kd={skd/steps:.3f} ({kd_ms:.1f} ms/step teacher+KD)" if teacher is not None else "") + \
                  (f" rep={srep/steps:.3f}" if "rep_gt_w" in loss_kw else "")
        print(f"Ep {ep:03d}/{args.epochs} | loss={sl/steps:.3f} (obj={so/steps:.3f} cls={sc/steps:.3f} box={sb/steps:.3f} rng={(sl-so-sc-sb-skd-srep)/steps:.4f}){v25} | lr={sched.get_last_lr()[0]:.5f} | {dt:.1f}s ({(len(sampler) if sampler is not None else len(train_ds))/dt:.0f} img/s)"
              f"{f' | sparsity={pruner.sparsity:.3f}' if pruner is not None else ''}", flush=True)

        if ep % args.eval_every == 0 or ep == args.epochs:
            em = ema.ema  # all evaluation / checkpoint selection on EMA weights
            # Operating point: the threshold at which person-free HardNeg images give 0.10 FP/img. Recall/precision are
            # reported there and checkpoint selection uses those recalls (a fixed 0.35 threshold says nothing about it).
            # One pass per eval set, same metrics as hardneg_scores + eval_suite x9 + output_range (see run_eval_block).
            # Face sets: GT expanded to the head box the head class is trained on (raw face GT caps IoU at ~0.59).
            E = run_eval_block(em, val_ld, ufdd_ld, extra_ld, gpu_aug, ax, ay, st, device)
            t_op, n_hn, rng_mx, rng_out, score = E["t_op"], E["n_hn"], E["rng_mx"], E["rng_out"], E["score"]
            ap_b, rb, pb, ap_h, rh, ph = (E[k] for k in ("ap_b", "rb", "pb", "ap_h", "rh", "ph"))
            ap_uf, ruf, puf, ap_um, rum, ap_ud, rud, pud = (E[k] for k in ("ap_uf", "ruf", "puf", "ap_um", "rum", "ap_ud", "rud", "pud"))
            ap_df, rdf, pdf, ap_mb, rmb, ap_hb, rhb, ap_db, rdb = (E[k] for k in ("ap_df", "rdf", "pdf", "ap_mb", "rmb", "ap_hb", "rhb", "ap_db", "rdb"))
            print(
                f"  [EVAL AP50 | R/P @ thr={t_op:.3f} = HardNeg FP/img 0.10 (n={n_hn}) | HardNeg FP/img @0.35={E['fp35']:.3f} @0.50={E['fp50']:.3f}]\n"
                f"                      FG-Body(>=16px): AP={ap_b:.3f} R={rb:.3f} P={pb:.3f} | FG-Head(>=12px): AP={ap_h:.3f} R={rh:.3f} P={ph:.3f}\n"
                f"                      UFDD(head-GT) Focus: AP={ap_uf:.3f} R={ruf:.3f} P={puf:.3f} | Motion: AP={ap_um:.3f} R={rum:.3f} | Dark: AP={ap_ud:.3f} R={rud:.3f} P={pud:.3f}\n"
                f"                      DarkFace(head-GT): AP={ap_df:.3f} R={rdf:.3f} P={pdf:.3f} | MildBokeh(r=1.6): AP={ap_mb:.3f} R={rmb:.3f} | HeavyBokeh(r=6.5): AP={ap_hb:.3f} R={rhb:.3f}"
                f" | DepthBGFocus(r<=10): AP={ap_db:.3f} R={rdb:.3f}\n"
                f"                      OutRange(EMA): max|reg|={rng_mx[0]:.2f} max|obj|={rng_mx[1]:.2f} max|cls|={rng_mx[2]:.2f} outside[-2.84,2.95]{'' if HINGE_ALL else '(reg ch)'}={rng_out:.4%}",
                flush=True,
            )
            if score > best_score and (pruner is None or pruner.done()):  # V2.7: pruned runs select at full sparsity only
                best_score = score
                torch.save({"epoch": ep, "model": em.state_dict(), "model_raw": model.state_dict(), "score": score, "op_thr": t_op,
                            "contract": contract, **({"arch": arch} if arch else {}),
                            **({"prune": pruner.state()} if pruner is not None else {})},
                           os.path.join(args.out_dir, "best_v2.pt"))
                print(f"  [SAVED] best_v2.pt (EMA weights, recall@FP0.10 score={score:.4f})", flush=True)

        # Every epoch: resumable checkpoint (atomic), so a WSL shutdown costs at most one epoch
        tmp = last_path + ".tmp"
        torch.save({"epoch": ep, "model": model.state_dict(), "ema": ema.ema.state_dict(), "ema_updates": ema.updates, "contract": contract,
                    "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "best_score": best_score, **({"arch": arch} if arch else {}),
                    **({"prune": pruner.state()} if pruner is not None else {}),
                    **({"feat_kd": feat_kd.state_dict()} if feat_kd is not None else {})}, tmp)
        os.replace(tmp, last_path)


if __name__ == "__main__":
    main()
