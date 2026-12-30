"""V2.5 training extras for train_v2.py. Every one is off by default; train_v2.py only calls in here when its flag is set.
  --obj-iou-target [FLOOR]  positive obj target = max(IoU(pred box, GT), FLOOR), IoU detached (IoU-aware obj, VFL-style)
  --kd-teacher / --kd-w     output distillation from a wide teacher run on the clean (pre-degradation) batch:
                            obj / cls Bernoulli KL to the teacher's probabilities (logits clamped to the +-2.8 hinge range),
                            weighted by teacher foreground, + GIoU to the teacher's decoded boxes where teacher obj > thr
  --kd-feat-w               channel-wise distillation (CWD) on the three head inputs, 1x1 adapters for the channel gap
  --rep-gt-w / --rep-box-w  Repulsion Loss (RepGT / RepBox) between same-class crowd members
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

HINGE = 2.8
P_FLOOR = 1.0 / (1.0 + math.exp(HINGE))  # sigmoid(-2.8): every background logit sits at the hinge floor


def box_iou_aligned(p, t, eps=1e-6):
    """IoU of row-aligned boxes [..., 4] xyxy (same maths as train_v2.giou_loss)."""
    ix1, iy1 = torch.maximum(p[..., 0], t[..., 0]), torch.maximum(p[..., 1], t[..., 1])
    ix2, iy2 = torch.minimum(p[..., 2], t[..., 2]), torch.minimum(p[..., 3], t[..., 3])
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    ap = (p[..., 2] - p[..., 0]).clamp(min=0) * (p[..., 3] - p[..., 1]).clamp(min=0)
    at = (t[..., 2] - t[..., 0]).clamp(min=0) * (t[..., 3] - t[..., 1]).clamp(min=0)
    return inter / (ap + at - inter + eps)


@torch.no_grad()
def obj_iou_targets(tgt_obj, pos_mask, pred_xyxy, tgt_xyxy, floor, power=1.0, sat=1.0):
    """Dense (no host sync): positives get (min(IoU / sat, 1.0) ** power) clamped >= floor, else hard 0.
    Default (power=1.0, sat=1.0) reproduces V2.5 exact IoU; power=0.35, sat=0.75 keeps IoU calibration without
    suppressing body positive scores below the 0.15 gate at FP=0.004."""
    iou = box_iou_aligned(pred_xyxy.float(), tgt_xyxy.float())
    if sat < 1.0:
        iou = (iou / float(sat)).clamp(max=1.0)
    iou = iou.clamp(min=floor, max=1.0)
    if power != 1.0:
        iou = iou.pow(float(power))
    return torch.where(pos_mask, iou, tgt_obj)


def _bern_kl(logit, p):
    """KL(Bernoulli(p) || Bernoulli(sigmoid(logit))) = BCE(logit, p) - H(p); same gradient as soft BCE, 0 at a match."""
    p_c = p.clamp(1e-6, 1.0 - 1e-6)
    ent = -(p_c * p_c.log() + (1.0 - p_c) * (1.0 - p_c).log())
    return F.binary_cross_entropy_with_logits(logit, p_c, reduction="none") - ent


def kd_loss(s_preds, t_preds, ax, ay, st, decode, giou, box_thr=0.5, hinge=HINGE, bg_w=0.0, sample_mask=None,
            bg_valid=None, bg_mean_norm=False, t_preds_bg=None, fn_boost=1.0):
    """Output KD. s_preds / t_preds [B,N,7] raw head outputs.
    Foreground weight w = (p_obj_t - sigmoid(-hinge)) / (1 - sigmoid(-hinge)) >= 0.
    When bg_w > 0, adds background obj KL weighted by bg_w.
    V2.18 upgrades (all off by default for legacy bit-exactness):
      - bg_valid ([B,N] bool/float): restricts background obj KL to valid fully-labeled non-pos/non-ignore cells.
      - bg_mean_norm (bool): normalizes background KL by fixed anchor-mean scaling (bg_m.sum()/200) instead of
        collapsing w.sum(), preventing background blowup when teacher foreground mass shrinks under Same-Batch KD.
      - t_preds_bg ([B,N,7]): Dual-View KD — Clean-View t_preds supervises foreground (obj/cls/box), while
        Same-Batch t_preds_bg supervises background + seam + pure-neg obj.
      - fn_boost (>1.0): asymmetric false-negative rescue multiplier on foreground obj KL when p_T > 0.30 and p_T > p_S.
    When sample_mask ([B], 1=apply KD, 0=skip) is given, masked samples contribute 0 to all KD terms."""
    s, t = s_preds.float(), t_preds.detach().float()
    p_floor = 1.0 / (1.0 + math.exp(float(hinge)))
    p_t = torch.sigmoid(t[..., 4:7].clamp(-float(hinge), float(hinge)))     # [B,N,3] obj, body, head
    sm = sample_mask.float().view(-1, 1) if sample_mask is not None else None
    w = ((p_t[..., 0] - p_floor) / (1.0 - p_floor)).clamp(min=0.0)          # [B,N]
    if sm is not None:
        w = w * sm
    norm = w.sum().clamp(min=1.0)
    kl = _bern_kl(s[..., 4:7], p_t)
    w_obj = w
    if fn_boost > 1.0:
        p_s_obj = torch.sigmoid(s[..., 4].detach())
        fn_m = (p_t[..., 0] > 0.30) & (p_t[..., 0] > p_s_obj)
        w_obj = torch.where(fn_m, w * float(fn_boost), w)
    l_obj = (kl[..., 0] * w_obj).sum() / norm
    if bg_w > 0.0:
        bg_m = (1.0 - w) if sm is None else ((1.0 - w) * sm)
        if bg_valid is not None:
            bg_m = bg_m * bg_valid.float()
        if t_preds_bg is not None:
            # Strict spatial partition: cells where Clean-View teacher sees foreground (p_T >= 0.15) are 100% owned
            # by Clean-View fg KD and never pulled back down by degraded Same-Batch bg KD.
            bg_m = bg_m * (p_t[..., 0] < 0.15).float()
            p_t_bg = torch.sigmoid(t_preds_bg.detach().float()[..., 4].clamp(-float(hinge), float(hinge)))
            kl_bg = _bern_kl(s[..., 4], p_t_bg)
        else:
            kl_bg = kl[..., 0]
        if bg_mean_norm:
            bg_den = bg_m.sum()
            if bg_den > 0.0:
                l_obj = l_obj + float(bg_w) * 200.0 * (kl_bg * bg_m).sum() / bg_den
        else:
            l_obj = l_obj + float(bg_w) * (kl_bg * bg_m).sum() / norm
    l_cls = (kl[..., 1:].sum(-1) * w).sum() / norm
    m = (p_t[..., 0] > box_thr) & (w > 0)
    wm = w * m
    sb = decode(s[..., :4], ax[None, :], ay[None, :], st[None, :])
    tb = decode(t[..., :4], ax[None, :], ay[None, :], st[None, :])
    gl = giou(sb.reshape(-1, 4), tb.reshape(-1, 4)).reshape(wm.shape)      # dense: no host sync
    l_box = 3.0 * (gl * wm).sum() / wm.sum().clamp(min=1e-6)
    return l_obj, l_cls, l_box


class HeadInputs:
    """Forward-pre-hooks capturing the three head inputs (P2 / N3 / N4) of a S5M2XShuffleYOLOX. Register AFTER ModelEMA
    deep-copies the student (a deepcopy would carry the hooks into the EMA model)."""
    def __init__(self, model):
        self.feats = []
        self.enabled = True
        self.handles = [getattr(model, n).register_forward_pre_hook(self._hook) for n in ("head8", "head16", "head32")]

    def _hook(self, mod, inp):
        if self.enabled:
            self.feats.append(inp[0])

    def pop(self):
        f, self.feats = self.feats, []
        return f


class FeatKD(nn.Module):
    """CWD (Shu et al., ICCV 2021): per channel, softmax over H*W at temperature tau, KL(teacher || student) * tau^2,
    mean over batch x channels, averaged over the 3 scales. Student features go through a 1x1 conv to the teacher's
    width (trained with the student, never part of the deployed model / its state_dict)."""
    def __init__(self, c_s, c_t, tau=1.0):
        super().__init__()
        self.tau = tau
        self.align = nn.ModuleList(nn.Conv2d(c_s, c_t, 1) for _ in range(3))

    def forward(self, fs, ft, sample_mask=None, valid_mask=None):
        loss = fs[0].sum() * 0.0
        sm = sample_mask.float() if sample_mask is not None else None
        for a, b, conv in zip(fs, ft, self.align):
            a = conv(a.float())
            B, C, H, W = b.shape
            if valid_mask is not None:
                va = F.interpolate(valid_mask.float(), size=(H, W), mode="area").reshape(B, 1, H * W)
                vm = va >= 0.99  # strictly exclude black letterbox bars & straddling seam cells
                has_strict = vm.any(dim=-1, keepdim=True)
                vm = torch.where(has_strict, vm, va > 0.0)
                has_any = vm.any(dim=-1).squeeze(1).float()  # [B]
                a_m = (a.reshape(B, C, -1) / self.tau).masked_fill(~vm, -1e4)
                b_m = (b.detach().float().reshape(B, C, -1) / self.tau).masked_fill(~vm, -1e4)
                ls = F.log_softmax(a_m, dim=-1)
                lt = F.log_softmax(b_m, dim=-1)
                pt = torch.where(vm, lt.exp(), torch.zeros_like(lt))
                kl = (pt * (lt - ls)).sum(-1)  # [B, C], strictly zero grad on ~vm black bars
                eff_sm = has_any if sm is None else (sm * has_any)
                m = eff_sm.view(B, 1)
                denom = (m.sum() * C).clamp(min=1.0)
                loss = loss + (kl * m).sum() / denom * self.tau ** 2
            else:
                ls = F.log_softmax(a.reshape(B, C, -1) / self.tau, dim=-1)
                lt = F.log_softmax(b.detach().float().reshape(B, C, -1) / self.tau, dim=-1)
                kl = (lt.exp() * (lt - ls)).sum(-1)  # [B, C]
                if sm is not None:
                    m = sm.view(B, 1)
                    denom = (m.sum() * C).clamp(min=1.0)
                    loss = loss + (kl * m).sum() / denom * self.tau ** 2
                else:
                    loss = loss + kl.mean() * self.tau ** 2
        return loss / len(fs)


class CrossKD(nn.Module):
    """CrossKD (Wang et al., CVPR 2024): route student neck features through 1x1+BN+ReLU adapters into the frozen
    teacher's post-ReLU detection heads (head8/16/32) to produce cross-head predictions [B, 1680, 7]."""
    def __init__(self, c_s, c_t):
        super().__init__()
        self.align = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c_s, c_t, 1, bias=False), nn.BatchNorm2d(c_t), nn.ReLU(inplace=True))
            for _ in range(3)
        )

    def forward(self, fs, teacher):
        heads = (teacher.head8, teacher.head16, teacher.head32)
        outs = []
        for f, conv, h in zip(fs, self.align, heads):
            x = conv(f)
            outs.append(h(x, x.shape[2] * x.shape[3]))
        return torch.cat(outs, dim=2).transpose(1, 2)  # [B, 1680, 7]


def smooth_ln(x, sigma=0.5):
    x = x.clamp(max=1.0 - 1e-6)
    return torch.where(x <= sigma, -torch.log1p(-x), (x - sigma) / (1.0 - sigma) - math.log(1.0 - sigma))


def repulsion_loss(pred_xyxy, pos_mask, tgt_xyxy, tgt_cls, gt, gv, rep_gt_w, rep_box_w, num_pos, chunk=4096):
    """Repulsion Loss (Wang et al., CVPR 2018), same class only (a head always sits inside its body box).
    RepGT : each positive prediction vs the most-overlapping OTHER same-class GT of its image, smooth_ln(IoG), / num_pos.
    RepBox: pairs of positive predictions in one image assigned to different same-class GTs, smooth_ln(IoU),
            / number of overlapping pairs.
    The assigned GT of a positive is recovered by coordinates (tgt_xyxy is an exact gather of gt); identical duplicate
    GT boxes are therefore never repelled from each other, which is the only sensible choice anyway."""
    bi, ai = pos_mask.nonzero(as_tuple=True)
    pb = pred_xyxy[bi, ai].float()                       # [P,4]
    tb = tgt_xyxy[bi, ai].float()
    pc = tgt_cls[bi, ai].argmax(-1)                      # [P]
    total = pred_xyxy.sum() * 0.0
    if rep_gt_w > 0:
        lg = []
        for s in range(0, len(bi), chunk):
            sl = slice(s, s + chunk)
            g = gt[bi[sl]]                               # [c,G,5]
            cand = gv[bi[sl]] & (g[..., 4] == pc[sl, None].float()) & ~(g[..., :4] == tb[sl, None, :]).all(-1)
            p = pb[sl, None, :]
            iw = (torch.minimum(p[..., 2], g[..., 2]) - torch.maximum(p[..., 0], g[..., 0])).clamp(min=0)
            ih = (torch.minimum(p[..., 3], g[..., 3]) - torch.maximum(p[..., 1], g[..., 1])).clamp(min=0)
            ag = ((g[..., 2] - g[..., 0]) * (g[..., 3] - g[..., 1])).clamp(min=1e-6)
            iog = torch.where(cand, iw * ih / ag, torch.zeros_like(ag)).amax(dim=1)
            lg.append(smooth_ln(iog).sum())
        total = total + rep_gt_w * torch.stack(lg).sum() / num_pos
    if rep_box_w > 0:
        num, den = [], 0
        counts = torch.bincount(bi, minlength=pos_mask.shape[0]).tolist()
        o = 0
        for n in counts:
            if n >= 2:
                p, t, c = pb[o:o + n], tb[o:o + n], pc[o:o + n]
                diff = (c[:, None] == c[None, :]) & ~(t[:, None, :] == t[None, :, :]).all(-1)
                diff = torch.triu(diff, diagonal=1)
                iou = box_iou_aligned(p[:, None, :], p[None, :, :])
                pair = diff & (iou > 0)
                num.append(torch.where(pair, smooth_ln(iou), torch.zeros_like(iou)).sum())
                den = den + pair.sum()
            o += n
        if num:
            total = total + rep_box_w * torch.stack(num).sum() / (den + 1e-6)
    return total


class AuxKPHead(nn.Module):
    """Training-only 5-keypoint (nose, l_sho, r_sho, l_hip, r_hip) Gaussian heatmap auxiliary head on S8 (32x40)
    and S16 (16x20). Attached externally (never inside model.state_dict -> 0 B / 0 us at deployment).
    Forces backbone/neck features to encode shoulder-hip topology under dark/blur/tilt."""
    def __init__(self, c_in: int, num_kps: int = 5):
        super().__init__()
        self.num_kps = num_kps
        self.p8 = nn.Conv2d(c_in, num_kps, 1)
        self.p16 = nn.Conv2d(c_in, num_kps, 1)
        prior = -math.log((1.0 - 0.01) / 0.01)
        nn.init.constant_(self.p8.bias, prior)
        nn.init.constant_(self.p16.bias, prior)

    @staticmethod
    def _hm_focal_loss(logits: torch.Tensor, target: torch.Tensor, img_mask: torch.Tensor) -> torch.Tensor:
        """Vectorized CenterNet penalty-reduced focal loss on [B, K, H, W] with zero GPU->CPU syncs."""
        lg = logits.float()
        tg = target.float()
        wm = img_mask.float().view(-1, 1, 1, 1)
        p = torch.sigmoid(lg).clamp(1e-6, 1.0 - 1e-6)
        pos = tg.ge(0.99)
        neg_w = (1.0 - tg).pow(4)
        pos_loss = -((1.0 - p).detach().pow(2)) * F.logsigmoid(lg) * pos.float() * wm
        neg_loss = -(p.detach().pow(2)) * neg_w * F.logsigmoid(-lg) * (~pos).float() * wm
        n_pos = (pos.float() * wm).sum().clamp(min=1.0)
        return (pos_loss.sum() + neg_loss.sum()) / n_pos

    @torch.no_grad()
    def _build_heatmaps(self, boxes_list, H: int, W: int, stride: float, device):
        """Vectorized zero-sync GPU Gaussian heatmap builder (~10x faster than per-img/kp loops)."""
        B, K = len(boxes_list), self.num_kps
        hm = torch.zeros((B * K, H, W), device=device, dtype=torch.float32)
        img_mask_cpu = torch.zeros((B,), dtype=torch.bool)
        bks, xs, ys = [], [], []
        for b, bx in enumerate(boxes_list):
            if bx.numel() == 0 or bx.shape[1] < 5 + 3 * K:
                continue
            # boxes_list lives on CPU: filter cheaply on CPU, transfer ONE compact tensor to GPU
            body_m = (bx[:, 4] == 0.0)
            if not body_m.any():
                continue
            kp = bx[body_m, 5:5 + 3 * K].reshape(-1, K, 3)
            vis = (kp[..., 2] >= 0.30) & (kp[..., 0] >= 0.0) & (kp[..., 0] < 320.0) & (kp[..., 1] >= 0.0) & (kp[..., 1] < 256.0)
            if not vis.any():
                continue
            img_mask_cpu[b] = True
            _, ki = vis.nonzero(as_tuple=True)
            pts = kp[vis]
            bks.append(b * K + ki)
            xs.append(pts[:, 0])
            ys.append(pts[:, 1])
        img_mask = img_mask_cpu.to(device, non_blocking=True)
        if not bks:
            return hm.view(B, K, H, W), img_mask
        bk_t = torch.cat(bks).to(device, non_blocking=True)
        gx_all = (torch.cat(xs).to(device, non_blocking=True) / stride).clamp(0.0, W - 1.0)
        gy_all = (torch.cat(ys).to(device, non_blocking=True) / stride).clamp(0.0, H - 1.0)
        yy, xx = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32),
            torch.arange(W, device=device, dtype=torch.float32),
            indexing="ij",
        )
        inv2s2 = 1.0 / (2.0 * (1.15 ** 2))
        chunk = 512
        for s in range(0, len(bk_t), chunk):
            e = min(s + chunk, len(bk_t))
            gx, gy, idx_bk = gx_all[s:e], gy_all[s:e], bk_t[s:e]
            d2 = (xx[None, :, :] - gx[:, None, None]).square() + (yy[None, :, :] - gy[:, None, None]).square()
            g = torch.exp(-d2 * inv2s2)
            ix = gx.round().long().clamp(0, W - 1)
            iy = gy.round().long().clamp(0, H - 1)
            g[torch.arange(e - s, device=device), iy, ix] = 1.0
            hm.index_reduce_(0, idx_bk, g, "amax", include_self=True)
        return hm.view(B, K, H, W), img_mask

    def forward(self, s_feats, boxes_list):
        f8, f16 = s_feats[0], s_feats[1]
        dev = f8.device
        l8 = self.p8(f8)
        l16 = self.p16(f16)
        t8, m8 = self._build_heatmaps(boxes_list, l8.shape[2], l8.shape[3], 8.0, dev)
        t16, m16 = self._build_heatmaps(boxes_list, l16.shape[2], l16.shape[3], 16.0, dev)
        return 0.65 * self._hm_focal_loss(l8, t8, m8) + 0.35 * self._hm_focal_loss(l16, t16, m16)
