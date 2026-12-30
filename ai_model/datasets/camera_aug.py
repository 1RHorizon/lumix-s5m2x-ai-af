"""S5M2X camera-domain GPU augmentation (V2.1). Device-agnostic (CUDA for training, CPU for PTQ calibration sets).

Pipeline (linear light, gamma 2.2):  highlight boost -> thin-lens defocus -> motion -> low-light/ISO -> V-Log -> NV12 4:2:0

Defocus model
  * CoC radius in px @ 320-wide:  r(x) = min(K * |D(x) - D_f|, R_MAX)
    D = relative disparity in [0, 1] (255 = near) from precompute_depth.py. CoC is linear in disparity, so the
    affine ambiguity of monocular disparity is absorbed by the random K / D_f.
    Physical reference (full-frame 35.6 mm / 320 px):  50/1.4 @2m vs inf ~4 px | 85/1.8 @3m ~6 px | 85/1.4 @2m ~12 px
  * Render: each pixel goes to its nearest disparity layer on a grid aligned to the focal plane
    (layer k sits at D_f + k/(N_STEPS-1), radius K*|k|/(N_STEPS-1); k = 0 is exactly in focus, so in-focus surfaces
    are never self-occluded or see-through). Each layer's premultiplied colour + alpha is blurred with its own PSF
    (FFT, kernel-size independent) and composited far->near with 'over', then normalised by accumulated alpha:
      - CoC varies with depth in <= K/(N_STEPS-1) px steps (no sharp/blurred ghost blending),
      - blurred foreground partially occludes sharp background; sharp foreground does not bleed into background,
      - letterbox bars and image borders are excluded (normalised convolution) -> no dark edge bleeding.
  * Focus modes: background focus (near subjects blurred, AF miss), near focus (subject sharp, bokeh background),
    focus closer than scene, and spatially uniform blur. Samples without a depth map use a random tilted plane.
  * LDR JPEGs have clipped speculars -> boost near-clipped pixels before blurring so bokeh balls stay bright.
Returns the per-pixel CoC map so the loss can ignore tiny boxes obliterated by blur.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

H_IN, W_IN = 256, 320
R_MAX = 14.0                 # max CoC radius (px @320)
PAD = 15                     # kernel half-size, must exceed R_MAX + 0.5
HF, WF = 288, 352            # FFT size >= (H_IN + 2*PAD, W_IN + 2*PAD), 2^5 * {9, 11}
N_STEPS = 20                 # disparity [0,1] split into N_STEPS-1 steps -> N_STEPS+1 layers; step <= 28/19 ~ 1.5 px
HL_THR = 0.94                # highlight boost threshold (linear; ~sRGB 248) — only already-clipped pixels


def _u(n, lo, hi, device):
    return torch.empty(n, device=device).uniform_(lo, hi)


def bokeh_kernels(radius, blades, ring, aspect, angle):
    """All args [N] tensors (angle in rad, blades<5 -> circular). Returns [N, 2P+1, 2P+1] unit-sum PSFs.
    Anti-aliased polygon/circular aperture + optional spherical-aberration bright rim + cat-eye squash."""
    dev = radius.device
    t = torch.arange(-PAD, PAD + 1, device=dev, dtype=torch.float32)
    yy, xx = torch.meshgrid(t, t, indexing="ij")
    ca, sa = torch.cos(angle)[:, None, None], torch.sin(angle)[:, None, None]
    xr = xx * ca - yy * sa
    yr = (xx * sa + yy * ca) / aspect.clamp(min=0.5)[:, None, None]
    dist = torch.sqrt(xr * xr + yr * yr)
    r = radius[:, None, None]
    sec = 2.0 * math.pi / blades.clamp(min=1).float()[:, None, None]
    local = torch.remainder(torch.atan2(yr, xr) + math.pi, sec) - 0.5 * sec
    poly_r = r * torch.cos(0.5 * sec) / torch.cos(local).clamp(min=1e-4)
    edge = torch.where((blades >= 5)[:, None, None], poly_r, r.expand_as(dist))
    k = (edge - dist + 0.5).clamp(0.0, 1.0)
    nd = dist / edge.clamp(min=1e-4)
    k = k * (1.0 + ring[:, None, None] * torch.exp(-((nd - 0.88) / 0.14) ** 2))
    return k / k.sum(dim=(1, 2), keepdim=True).clamp(min=1e-8)


def motion_kernels(length, angle):
    """Anti-aliased line PSFs. length/angle [N] (px, rad) -> [N, 2P+1, 2P+1]."""
    dev = length.device
    t = torch.arange(-PAD, PAD + 1, device=dev, dtype=torch.float32)
    yy, xx = torch.meshgrid(t, t, indexing="ij")
    c, s = torch.cos(angle)[:, None, None], torch.sin(angle)[:, None, None]
    along = (xx * c + yy * s).abs() - 0.5 * length[:, None, None]
    perp = -xx * s + yy * c
    k = (1.0 - torch.sqrt(along.clamp(min=0.0) ** 2 + perp ** 2)).clamp(min=0.0)
    return k / k.sum(dim=(1, 2), keepdim=True).clamp(min=1e-8)


def _pad_fft(x):
    x = F.pad(x, (PAD, PAD, PAD, PAD), mode="replicate")
    return F.pad(x, (0, WF - x.shape[-1], 0, HF - x.shape[-2]))


def _kernel_fft(k):
    """[..., k, k] spatial PSF -> [..., HF, WF//2+1] spectrum with the kernel centre at the origin."""
    kp = F.pad(k, (0, WF - k.shape[-1], 0, HF - k.shape[-2]))
    return torch.fft.rfft2(torch.roll(kp, shifts=(-PAD, -PAD), dims=(-2, -1)))


def composite_blur(lin, valid, kern, layer_idx=None):
    """Layered normalised-convolution renderer (hard layer assignment).
    lin [M,3,H,W] linear RGB (may exceed 1), valid [M,1,H,W] content mask, kern [M,L,k,k] PSF per layer (far -> near),
    layer_idx [M,1,H,W] float integer layer of each pixel in [0, L-1] (required if L > 1)."""
    M, _, H, W = lin.shape
    L = kern.shape[1]
    kf = _kernel_fft(kern).unsqueeze(2)                       # [M, L, 1, HF, WF/2+1]
    x4 = _pad_fft(torch.cat([lin * valid, valid], dim=1))     # [M, 4, HF, WF]
    ip = _pad_fft(layer_idx) if L > 1 else None
    acc_c = lin.new_zeros(M, 3, H, W)
    acc_a = lin.new_zeros(M, 1, H, W)
    for l in range(L):
        xl = x4 if ip is None else x4 * (ip == l)
        y = torch.fft.irfft2(torch.fft.rfft2(xl) * kf[:, l], s=(HF, WF))[..., PAD:PAD + H, PAD:PAD + W]
        a = y[:, 3:].clamp(0.0, 1.0)
        acc_c = y[:, :3] + (1.0 - a) * acc_c
        acc_a = a + (1.0 - a) * acc_a
    return acc_c / acc_a.clamp(min=1e-4)


def highlight_boost(lin, gain):
    """Near-clipped LDR pixels -> scene-referred speculars. gain [M] (0 = off); smoothstep on linear luminance above
    HL_THR (luminance, not max channel: tinted near-whites in focus would otherwise jump to pure white blotches)."""
    y = 0.2126 * lin[:, 0:1] + 0.7152 * lin[:, 1:2] + 0.0722 * lin[:, 2:3]
    t = ((y - HL_THR) / (1.0 - HL_THR)).clamp(0.0, 1.0)
    return lin * (1.0 + gain.view(-1, 1, 1, 1) * t * t * (3.0 - 2.0 * t))


def valid_quantile(d, valid, q):
    """Per-sample quantile q [M] of d over valid pixels (subsampled 8x)."""
    M = d.shape[0]
    ds = d[:, 0, ::8, ::8].reshape(M, -1)
    vs = valid[:, 0, ::8, ::8].reshape(M, -1) > 0.5
    srt, _ = torch.where(vs, ds, torch.full_like(ds, float("inf"))).sort(dim=1)
    n = vs.sum(dim=1).clamp(min=1)
    out = srt.gather(1, (q.clamp(0.0, 1.0) * (n - 1)).round().long()[:, None]).squeeze(1)
    return torch.where(torch.isfinite(out), out, torch.full_like(out, 0.5))


class GpuCameraAug(nn.Module):
    def __init__(self, device, n_steps=N_STEPS):
        super().__init__()
        self.n_steps = n_steps
        self.register_buffer("grid_x", torch.linspace(-1.0, 1.0, W_IN, device=device).view(1, 1, 1, W_IN))
        self.register_buffer("grid_y", torch.linspace(-1.0, 1.0, H_IN, device=device).view(1, 1, H_IN, 1))
        self.register_buffer("px_x", torch.arange(W_IN, device=device, dtype=torch.float32).view(1, 1, 1, W_IN))
        self.register_buffer("px_y", torch.arange(H_IN, device=device, dtype=torch.float32).view(1, 1, H_IN, 1))
        self.register_buffer("k_range", torch.arange(n_steps + 1, device=device, dtype=torch.float32))

    @staticmethod
    def _donor_full_canvas(rgb_donor, valid_donor):
        """Crop active content from a pure-negative donor [3,H,W] (excluding black letterbox bars) and resize to [3,H,W]
        with random mild crop + hflip so counterfactual pastes/bars never leak black letterbox edges."""
        v = valid_donor[0] > 0.5
        ys = torch.nonzero(v.any(dim=1)).flatten()
        xs = torch.nonzero(v.any(dim=0)).flatten()
        if len(ys) < 16 or len(xs) < 16:
            crop = rgb_donor
        else:
            y0, y1 = int(ys[0].item()), int(ys[-1].item()) + 1
            x0, x1 = int(xs[0].item()), int(xs[-1].item()) + 1
            ch, cw = y1 - y0, x1 - x0
            # Mild random sub-crop (75%..100%) for texture scale diversity
            sc = 0.75 + 0.25 * float(torch.rand(1).item())
            nh, nw = max(16, int(round(ch * sc))), max(16, int(round(cw * sc)))
            dy = int(torch.randint(0, max(1, ch - nh + 1), (1,)).item())
            dx = int(torch.randint(0, max(1, cw - nw + 1), (1,)).item())
            crop = rgb_donor[:, y0 + dy : y0 + dy + nh, x0 + dx : x0 + dx + nw]
        if float(torch.rand(1).item()) < 0.5:
            crop = crop.flip(-1)
        return F.interpolate(crop.unsqueeze(0), size=(H_IN, W_IN), mode="bilinear", align_corners=False).squeeze(0)

    @torch.no_grad()
    def _apply_bar_occlusion(self, rgb, valid, boxes_list, p_bar, is_pure_neg=None):
        """V2.18b anti-shortcut counterfactual augmentation:
        On positive images (prob p_bar):
          - Mode 1 (~40% when batch has pure negatives): Real hard-neg background swap behind smooth elliptical
            person silhouettes (breaks P(person | S5M2X railing / DTD / grid bg) = 0).
          - Mode 2 (~30% when batch has pure negatives): Foreground real-hard-neg vertical/horizontal/grid bars
            across bodies & >=18px heads (<=42% head coverage; <18px heads protected).
          - Mode 3 (~30%, or 100% fallback): Procedural 3D-shaded wood/metal/painted bars & grids (50% bg slats / 50% fg).
        On pure-negative images (prob 0.40 * p_bar when >=2 pure negatives exist in batch):
          - Anti-boundary-shortcut symmetry: blends 1-2 smooth elliptical patches from another pure-negative image
            using the exact same feathering, forcing P(person | elliptical blend edge) ~ 0.5."""
        B, dev = rgb.shape[0], rgb.device
        has_pos = torch.tensor(
            [bool(len(bx) > 0 and (bx[:, 4] >= 0).any()) for bx in boxes_list],
            device=dev, dtype=torch.bool,
        )
        if is_pure_neg is not None:
            neg_idx_all = is_pure_neg.to(dev).bool().nonzero().squeeze(1)
        else:
            neg_idx_all = (~has_pos).nonzero().squeeze(1)
        has_donors = int(len(neg_idx_all)) > 0

        sel = has_pos & (torch.rand(B, device=dev) < float(p_bar))
        out = rgb.clone()
        px_x_2d = self.px_x[0, 0]  # [1, W]
        px_y_2d = self.px_y[0, 0]  # [H, 1]

        if sel.any():
            idx = sel.nonzero().squeeze(1)
            M = len(idx)

            # Orientation: 75% vertical (+-12 deg), 15% horizontal (90+-10 deg), 10% crossed grid
            mode_u = torch.rand(M, device=dev)
            is_horiz = (mode_u >= 0.75) & (mode_u < 0.90)
            is_grid = mode_u >= 0.90
            ang = torch.where(
                is_horiz,
                (90.0 + _u(M, -10.0, 10.0, dev)) * (math.pi / 180.0),
                _u(M, -12.0, 12.0, dev) * (math.pi / 180.0),
            )
            ca = torch.cos(ang).view(M, 1, 1, 1)
            sa = torch.sin(ang).view(M, 1, 1, 1)
            coord = self.px_x * ca + self.px_y * sa  # [M, 1, H, W]

            period = _u(M, 20.0, 44.0, dev).view(M, 1, 1, 1)
            duty = _u(M, 0.18, 0.34, dev).view(M, 1, 1, 1)
            half_w = (0.5 * period * duty).clamp(min=2.0, max=7.0)
            phase = _u(M, 0.0, 1.0, dev).view(M, 1, 1, 1) * period
            u = torch.remainder(coord + phase, period) - 0.5 * period
            dist = u.abs()
            alpha = (half_w - dist + 0.5).clamp(0.0, 1.0)
            cyl = 0.78 + 0.24 * torch.cos(math.pi * (u / half_w.clamp(min=1.0)).clamp(-1.0, 1.0))

            if is_grid.any():
                g_mask = is_grid.view(M, 1, 1, 1)
                coord2 = -self.px_x * sa + self.px_y * ca
                period2 = _u(M, 26.0, 56.0, dev).view(M, 1, 1, 1)
                half_w2 = (_u(M, 0.14, 0.24, dev).view(M, 1, 1, 1) * 0.5 * period2).clamp(min=1.8, max=5.5)
                phase2 = _u(M, 0.0, 1.0, dev).view(M, 1, 1, 1) * period2
                u2 = torch.remainder(coord2 + phase2, period2) - 0.5 * period2
                alpha2 = (half_w2 - u2.abs() + 0.5).clamp(0.0, 1.0)
                alpha = torch.where(g_mask, torch.maximum(alpha, alpha2), alpha)

            # Procedural natural palettes (fallback / Mode 3)
            pal_u = torch.rand(M, device=dev)
            col = torch.empty((M, 3, 1, 1), device=dev)
            r_w = _u(M, 0.32, 0.56, dev)
            g_w = r_w * _u(M, 0.62, 0.78, dev)
            b_w = g_w * _u(M, 0.52, 0.72, dev)
            v_m = _u(M, 0.12, 0.44, dev)
            tint_m = _u(M, -0.03, 0.03, dev)
            v_l = _u(M, 0.56, 0.80, dev)
            is_wood = pal_u < 0.45
            is_metal = (pal_u >= 0.45) & (pal_u < 0.80)
            col[:, 0, 0, 0] = torch.where(is_wood, r_w, torch.where(is_metal, (v_m + tint_m).clamp(0.05, 0.9), v_l))
            col[:, 1, 0, 0] = torch.where(is_wood, g_w, torch.where(is_metal, v_m, (v_l * _u(M, 0.92, 1.0, dev))))
            col[:, 2, 0, 0] = torch.where(is_wood, b_w, torch.where(is_metal, (v_m - tint_m).clamp(0.05, 0.9), (v_l * _u(M, 0.84, 0.98, dev))))
            grad_y = 1.0 + _u(M, -0.14, 0.14, dev).view(M, 1, 1, 1) * self.grid_y
            grain = 1.0 + torch.randn((M, 1, H_IN, W_IN), device=dev) * 0.03
            bar_rgb = (col * cyl * grad_y * grain).clamp(0.0, 1.0)

            # Mode choice per sample:
            #   0 = Real hard-neg full bg behind elliptical person silhouettes (35% if donors & has_body)
            #   1 = Donor-palette 3D-shaded realistic bars (30% if donors: samples real donor color+lighting streak, zero collage artifacts)
            #   2 = Procedural wood/metal/painted 3D bars (35%, 50% bg slats / 50% fg bars)
            if has_donors:
                cm_u = torch.rand(M, device=dev)
                cf_mode = torch.where(cm_u < 0.35, 0, torch.where(cm_u < 0.65, 1, 2)).tolist()
                donor_picks = neg_idx_all[torch.randint(0, len(neg_idx_all), (M,), device=dev)].tolist()
            else:
                cf_mode = [2] * M
                donor_picks = [0] * M

            bg_slats_proc = (torch.rand(M, device=dev) < 0.50).tolist()
            bg_blend_strength = _u(M, 0.78, 0.95, dev).tolist()
            feather_span = _u(M, 0.30, 0.55, dev).tolist()
            keep_mask = torch.ones((M, 1, H_IN, W_IN), device=dev)
            eff_src_alpha = alpha.clone()
            idx_list = idx.tolist()

            for k, bi in enumerate(idx_list):
                bx = boxes_list[bi]
                bx_np = (bx.detach().cpu().numpy() if torch.is_tensor(bx) else bx) if len(bx) else None
                has_body = bool(bx_np is not None and (bx_np[:, 4] == 0).any())
                cm = cf_mode[k]
                # Never full-bg-swap head-only partial-label sets (WIDER/DarkFace) -> avoids floating heads & Clean-View body mismatch
                if cm == 0 and not has_body:
                    cm = 1
                if cm in (0, 1):
                    d_i = donor_picks[k]
                    donor_img = self._donor_full_canvas(rgb[d_i], valid[d_i])
                    if cm == 0:
                        # Real hard-neg full background canvas behind person
                        bar_rgb[k] = donor_img
                        eff_src_alpha[k, 0].fill_(bg_blend_strength[k])
                    else:
                        # Low-frequency real donor material/lighting + 3D cylindrical slat shading (no busy collage strips)
                        d_smooth = F.avg_pool2d(donor_img.unsqueeze(0), kernel_size=33, stride=1, padding=16).squeeze(0)
                        d_mean = donor_img.mean(dim=(1, 2), keepdim=True)
                        mat = 0.55 * d_smooth + 0.45 * d_mean
                        bar_rgb[k] = (mat * cyl[k] * grain[k]).clamp(0.0, 1.0)

                if bx_np is None or len(bx_np) == 0:
                    continue
                is_bg_mode = (cm == 0) or (cm == 2 and bg_slats_proc[k])
                fspan = feather_span[k]
                for row in bx_np:
                    cls_id = int(round(float(row[4])))
                    # In bg-swap modes, protect cls==-1 ignore regions too so Clean-View teacher never contradicts overwritten ignore people
                    if cls_id < 0 and not is_bg_mode:
                        continue
                    x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
                    if is_bg_mode:
                        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                        rx, ry = 0.52 * bw, 0.52 * bh
                        r2 = ((px_x_2d - cx) / max(rx, 1.0)).square() + ((px_y_2d - cy) / max(ry, 1.0)).square()
                        ell = ((r2 - 0.78) / fspan).clamp(0.0, 1.0)
                        keep_mask[k, 0] = torch.minimum(keep_mask[k, 0], ell)
                    elif cls_id == 1:
                        ix1, iy1 = max(0, int(math.floor(x1))), max(0, int(math.floor(y1)))
                        ix2, iy2 = min(W_IN, int(math.ceil(x2))), min(H_IN, int(math.ceil(y2)))
                        if ix2 <= ix1 or iy2 <= iy1:
                            continue
                        if max(bw, bh) < 18.0:
                            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                            rx, ry = 0.50 * bw, 0.50 * bh
                            r2 = ((px_x_2d - cx) / max(rx, 1.0)).square() + ((px_y_2d - cy) / max(ry, 1.0)).square()
                            ell = ((r2 - 0.85) / 0.30).clamp(0.0, 1.0)
                            keep_mask[k, 0] = torch.minimum(keep_mask[k, 0], ell)
                        else:
                            cov = float(alpha[k, 0, iy1:iy2, ix1:ix2].mean().item())
                            if cov > 0.42:
                                scale_k = min(0.35 / max(cov, 1e-4), 0.70)
                                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                                rx, ry = 0.50 * bw, 0.50 * bh
                                r2 = ((px_x_2d - cx) / max(rx, 1.0)).square() + ((px_y_2d - cy) / max(ry, 1.0)).square()
                                ell = (scale_k + (1.0 - scale_k) * ((r2 - 0.85) / 0.30).clamp(0.0, 1.0))
                                keep_mask[k, 0] = torch.minimum(keep_mask[k, 0], ell)

            eff_alpha = (eff_src_alpha * keep_mask * valid[idx]).clamp(0.0, 1.0)
            out[idx] = rgb[idx] * (1.0 - eff_alpha) + bar_rgb * eff_alpha

        # Anti-boundary-shortcut symmetry on pure negatives: apply same elliptical feathering from another pure negative
        if int(len(neg_idx_all)) >= 2:
            neg_sel_m = torch.rand(len(neg_idx_all), device=dev) < float(p_bar) * 0.45
            if neg_sel_m.any():
                n_targets = neg_idx_all[neg_sel_m].tolist()
                n_pool = neg_idx_all.tolist()
                for ni in n_targets:
                    # Pick a distinct pure-negative donor
                    di = n_pool[int(torch.randint(0, len(n_pool), (1,)).item())]
                    if di == ni:
                        di = n_pool[(n_pool.index(ni) + 1) % len(n_pool)]
                    donor_img = self._donor_full_canvas(rgb[di], valid[di])
                    n_ell = 1 if float(torch.rand(1).item()) < 0.65 else 2
                    patch_m = torch.zeros((1, H_IN, W_IN), device=dev)
                    # Restrict ellipse center inside target valid region
                    v = valid[ni, 0] > 0.5
                    ys = torch.nonzero(v.any(dim=1)).flatten()
                    xs = torch.nonzero(v.any(dim=0)).flatten()
                    y_hi = float(ys[-1].item()) if len(ys) else float(H_IN - 1)
                    x_hi = float(xs[-1].item()) if len(xs) else float(W_IN - 1)
                    y_lo = float(ys[0].item()) if len(ys) else 0.0
                    x_lo = float(xs[0].item()) if len(xs) else 0.0
                    for _ in range(n_ell):
                        cx = x_lo + float(torch.rand(1).item()) * max(x_hi - x_lo, 1.0)
                        cy = y_lo + float(torch.rand(1).item()) * max(y_hi - y_lo, 1.0)
                        rx = 12.0 + float(torch.rand(1).item()) * 44.0
                        ry = 14.0 + float(torch.rand(1).item()) * 56.0
                        fspan = 0.30 + float(torch.rand(1).item()) * 0.25
                        r2 = ((px_x_2d - cx) / rx).square() + ((px_y_2d - cy) / ry).square()
                        inside = (1.0 - ((r2 - 0.78) / fspan).clamp(0.0, 1.0))
                        patch_m[0] = torch.maximum(patch_m[0], inside)
                    alpha_n = (patch_m * valid[ni] * (0.75 + 0.20 * float(torch.rand(1).item()))).clamp(0.0, 1.0)
                    out[ni] = rgb[ni] * (1.0 - alpha_n) + donor_img * alpha_n

        return out

    # ---------------- defocus building blocks ----------------
    @staticmethod
    def _sample_shape(M, device):
        blades = torch.tensor([0, 0, 0, 7, 8, 9], device=device)[torch.randint(0, 6, (M,), device=device)]
        ring = torch.where(torch.rand(M, device=device) < 0.5, _u(M, 0.0, 0.35, device), torch.zeros(M, device=device))
        aspect = torch.where(torch.rand(M, device=device) < 0.3, _u(M, 0.80, 1.0, device), torch.ones(M, device=device))
        return blades, ring, aspect, _u(M, 0.0, math.pi, device)

    def _tilted_plane(self, theta):
        c, s = torch.cos(theta).view(-1, 1, 1, 1), torch.sin(theta).view(-1, 1, 1, 1)
        return 0.5 + (self.grid_x * c + self.grid_y * s) / (2.0 * (c.abs() + s.abs()))

    def _render_depth(self, lin, valid, disp, d_f, K, shape):
        M, S = len(lin), self.n_steps
        step = 1.0 / (S - 1)
        k_lo = torch.round(-d_f / step)                                                             # [M]
        idx = (torch.round((disp - d_f.view(-1, 1, 1, 1)) / step) - k_lo.view(-1, 1, 1, 1)).clamp(0, S)
        r_lay = (K[:, None] * step * (k_lo[:, None] + self.k_range[None]).abs()).clamp(max=R_MAX)  # [M, S+1]
        kern = bokeh_kernels(r_lay.reshape(-1), *[p.repeat_interleave(S + 1) for p in shape]).view(M, S + 1, 2 * PAD + 1, 2 * PAD + 1)
        out = composite_blur(lin, valid, kern, idx)
        r_map = (K.view(-1, 1, 1, 1) * (disp - d_f.view(-1, 1, 1, 1)).abs()).clamp(max=R_MAX) * valid
        return out, r_map

    def _render_uniform(self, lin, valid, r, shape):
        kern = bokeh_kernels(r, *shape).unsqueeze(1)
        return composite_blur(lin, valid, kern), r.view(-1, 1, 1, 1) * valid

    def _defocus(self, lin, valid, disp, has_depth, p_global, p_boost):
        M, dev = lin.shape[0], lin.device
        lin = highlight_boost(lin, torch.where(torch.rand(M, device=dev) < p_boost, _u(M, 2.0, 10.0, dev), torch.zeros(M, device=dev)))

        # Max CoC in frame: 25% light (0.6-3), 40% medium (3-8), 35% heavy (8-14) px
        u = torch.rand(M, device=dev)
        r_ext = torch.where(u < 0.25, _u(M, 0.6, 3.0, dev), torch.where(u < 0.65, _u(M, 3.0, 8.0, dev), _u(M, 8.0, R_MAX, dev)))
        shape = self._sample_shape(M, dev)
        out, r_map = torch.empty_like(lin), torch.empty_like(valid)

        is_glob = torch.rand(M, device=dev) < p_global
        gi, di = is_glob.nonzero().squeeze(1), (~is_glob).nonzero().squeeze(1)
        if len(gi):
            out[gi], r_map[gi] = self._render_uniform(lin[gi], valid[gi], r_ext[gi], [p[gi] for p in shape])
        if len(di):
            N = len(di)
            d = torch.where(has_depth[di].view(N, 1, 1, 1) > 0.5, disp[di], self._tilted_plane(_u(N, 0.0, 2.0 * math.pi, dev)))
            v = valid[di]
            # 40% background focus (q 2-30%) | 35% near focus (q 60-98%) | 25% focus closer than scene
            m = torch.rand(N, device=dev)
            q = torch.where(m < 0.40, _u(N, 0.02, 0.30, dev), _u(N, 0.60, 0.98, dev))
            d_f = torch.where(m < 0.75, valid_quantile(d, v, q), 1.0 + _u(N, 0.0, 0.3, dev))
            K = r_ext[di] / torch.maximum(d_f, 1.0 - d_f).clamp(min=0.05)
            out[di], r_map[di] = self._render_depth(lin[di], v, d, d_f, K, [p[di] for p in shape])
        return out, r_map

    # ---------------- public API ----------------
    @staticmethod
    def nv12_subsample(rgb: torch.Tensor) -> torch.Tensor:
        r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        u = -0.168736 * r - 0.331264 * g + 0.5 * b
        v = 0.5 * r - 0.418688 * g - 0.081312 * b
        u = F.interpolate(F.avg_pool2d(u, 2, 2), scale_factor=2, mode="nearest")
        v = F.interpolate(F.avg_pool2d(v, 2, 2), scale_factor=2, mode="nearest")
        return torch.cat([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], dim=1).clamp(0.0, 1.0)

    @torch.no_grad()
    def apply_eval_uniform(self, rgb, valid, radius, blades=0, ring=0.0):
        """Deterministic uniform bokeh (V2-comparable: mild r=1.6/8 blades/ring .08, heavy r=6.5/circle/ring .25)."""
        B, dev = rgb.shape[0], rgb.device
        shape = [torch.full((B,), blades, device=dev), torch.full((B,), ring, device=dev), torch.ones(B, device=dev), torch.zeros(B, device=dev)]
        out, _ = self._render_uniform(rgb.clamp(0.0, 1.0).pow(2.2), valid, torch.full((B,), radius, device=dev), shape)
        return self.nv12_subsample(out.clamp(0.0, 1.0).pow(1.0 / 2.2) * valid)

    @torch.no_grad()
    def apply_eval_depth_bgfocus(self, rgb, valid, disp, has_depth, r_ext=10.0, q=0.10):
        """Deterministic AF-miss eval: focus on the far 10% disparity quantile, near subjects blurred by depth."""
        B, dev = rgb.shape[0], rgb.device
        d = torch.where(has_depth.view(B, 1, 1, 1) > 0.5, disp, self._tilted_plane(torch.full((B,), 0.5 * math.pi, device=dev)))
        d_f = valid_quantile(d, valid, torch.full((B,), q, device=dev))
        K = r_ext / torch.maximum(d_f, 1.0 - d_f).clamp(min=0.05)
        shape = [torch.zeros(B, device=dev), torch.full((B,), 0.2, device=dev), torch.ones(B, device=dev), torch.zeros(B, device=dev)]
        out, r_map = self._render_depth(rgb.clamp(0.0, 1.0).pow(2.2), valid, d, d_f, K, shape)
        return self.nv12_subsample(out.clamp(0.0, 1.0).pow(1.0 / 2.2) * valid), r_map

    @torch.no_grad()
    def forward(self, rgb, valid, disp, has_depth, p_defocus=0.55, p_global=0.25, p_boost=0.6,
                p_motion=0.20, p_iso=0.45, p_vlog=0.25, force_iso=None, dark_guard=False,
                p_bar=0.0, boxes_list=None, is_pure_neg=None):
        """rgb [B,3,H,W] in [0,1] (letterboxed), valid [B,1,H,W] content mask, disp [B,1,H,W] in [0,1], has_depth [B].
        force_iso [B] bool (V2.4c low-light close-ups): always take the low-light/ISO branch, with the exposure gain mapped
        onto the darker part [0.12, 0.5] of its range (same random draws; None = V2.2 behaviour).
        dark_guard (V2.17 / S1R2 DATA-05): protect already-dark inputs (mean luma < 0.35) from double-blackout gain/noise.
        p_bar (V2.18b): probability of real-batch counterfactual hard-neg / railing overlay + neg-on-neg ellipse symmetry.
        Returns (nv12-roundtripped rgb, per-pixel CoC radius map [B,1,H,W])."""
        B, dev = rgb.shape[0], rgb.device
        if p_bar > 0.0 and boxes_list is not None:
            rgb = self._apply_bar_occlusion(rgb, valid, boxes_list, p_bar, is_pure_neg=is_pure_neg)
        lin = rgb.clamp(0.0, 1.0).pow(2.2)
        r_map = torch.zeros_like(valid)

        do_def = torch.rand(B, device=dev) < p_defocus
        if do_def.any():
            idx = do_def.nonzero().squeeze(1)
            lin[idx], r_map[idx] = self._defocus(lin[idx], valid[idx], disp[idx], has_depth[idx], p_global, p_boost)

        do_mot = torch.rand(B, device=dev) < p_motion
        if do_mot.any():
            idx = do_mot.nonzero().squeeze(1)
            M = len(idx)
            kern = motion_kernels(torch.randint(4, 15, (M,), device=dev).float(), _u(M, 0.0, math.pi, dev)).unsqueeze(1)
            lin[idx] = composite_blur(lin[idx], valid[idx], kern)

        # Low-light / backlit exposure + shot/read noise (clamp = sensor saturation after exposure gain)
        do_iso = torch.rand(B, device=dev) < p_iso
        if force_iso is not None:
            force_iso = force_iso.to(dev).bool()
            do_iso = do_iso | force_iso
        if do_iso.any():
            idx = do_iso.nonzero().squeeze(1)
            gain = torch.empty((len(idx), 1, 1, 1), device=dev).uniform_(0.12, 1.25)
            if force_iso is not None:
                gain = torch.where(force_iso[idx].view(-1, 1, 1, 1), 0.12 + (gain - 0.12) * (0.38 / 1.13), gain)
            sig = torch.empty((len(idx), 1, 1, 1), device=dev).uniform_(0.015, 0.075)
            if dark_guard:
                v_sum = valid[idx].sum(dim=(1, 2, 3), keepdim=True).clamp(min=1.0)
                luma = (rgb[idx] * valid[idx]).sum(dim=(1, 2, 3), keepdim=True) / (3.0 * v_sum)
                is_dark = luma < 0.35
                if force_iso is not None:
                    is_dark = is_dark & (~force_iso[idx].view(-1, 1, 1, 1))
                # Protect already-dark sources (ExDark/LLVIP/DarkFace/OI-dark): limit darkening to [0.70, 1.15], halve noise
                safe_gain = 0.70 + (gain - 0.12) * (0.45 / 1.13)
                gain = torch.where(is_dark, safe_gain, gain)
                sig = torch.where(is_dark, sig * 0.5, sig)
            sub = (lin[idx] * gain).clamp(0.0, 1.0)
            std = torch.sqrt(sub.clamp(min=1e-4) * (sig ** 2) + (sig * 0.25) ** 2)
            lin[idx] = (sub + torch.randn_like(sub) * std).clamp(0.0, 1.0)

        out = lin.clamp(0.0, 1.0).pow(1.0 / 2.2)
        do_vlog = torch.rand(B, device=dev) < p_vlog
        if do_vlog.any():
            idx = do_vlog.nonzero().squeeze(1)
            n = len(idx)
            a = torch.empty((n, 1, 1, 1), device=dev).uniform_(6.0, 22.0)
            log_im = torch.log1p(a * lin[idx].clamp(min=0.0)) / torch.log1p(a)
            blk = torch.empty((n, 1, 1, 1), device=dev).uniform_(0.08, 0.16)
            wht = torch.empty((n, 1, 1, 1), device=dev).uniform_(0.76, 0.88)
            flat = blk + log_im * (wht - blk)
            gray = flat.mean(dim=1, keepdim=True)
            sat = torch.empty((n, 1, 1, 1), device=dev).uniform_(0.45, 0.78)
            out[idx] = (gray + (flat - gray) * sat).clamp(0.0, 1.0)

        return self.nv12_subsample(out * valid), r_map
