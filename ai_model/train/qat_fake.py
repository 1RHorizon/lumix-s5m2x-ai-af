"""Per-tensor asymmetric UINT8 Fake-Quant QAT matching Acuity 5.21.1 (`asymmetric_affine`, `moving_average`).

Key design:
  1. `fold_and_cle_into_identity_bn(model)`: folds BN (with dead-channel zeroing) + runs CLE sweeps, then writes
     the equalized folded weights/biases back into `conv.weight` and `bn.bias` while setting every `BatchNorm2d`
     to exact identity (`weight=1, running_mean=0, running_var=1-eps`) and freezing `bn.weight` + BN stats.
     Result: `state_dict` is 100% identical to stock `S5M2XShuffleYOLOX` (`fw_sim.py` / `export_deploy.py` /
     `ModelEMA` work unmodified), while `conv.weight` IS the exact deployed weight tensor quantized by Acuity!
  2. `attach_qat_u8(model)`: patches `conv.forward` (only on the live training model, AFTER `ModelEMA` deepcopy)
     with per-tensor asymmetric UINT8 STE weight fake-quant, and attaches EMA-range (`moving_average`) activation
     fake-quant hooks on every ConvBNReLU, ShuffleUnit, non-ReLU ShuffleUnit BN, and head prediction conv.
"""
import copy
import types
import weakref
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_v2 import ConvBNReLU, QARepBlock, QARepDWPWBlock, ShuffleUnit, YOLOXDecoupledHead, equalize_cross_layer, fold_bn, fuse_qarep_for_qat


def fake_quant_u8(x: torch.Tensor, x_min: torch.Tensor, x_max: torch.Tensor) -> torch.Tensor:
    """Per-tensor asymmetric UINT8 [0, 255] fake-quant with Straight-Through Estimator (fp32 math)."""
    x32 = x.float()
    lo = torch.minimum(x_min.float(), torch.zeros((), device=x.device, dtype=torch.float32))
    hi = torch.maximum(x_max.float(), torch.zeros((), device=x.device, dtype=torch.float32))
    scale = ((hi - lo) / 255.0).clamp(min=1e-8)
    zp = torch.round(-lo / scale).clamp(0.0, 255.0)
    q = torch.round(x32 / scale + zp).clamp(0.0, 255.0)
    dq = (q - zp) * scale
    return (x32 + (dq - x32).detach()).to(x.dtype)


def fake_quant_weight_u8(w: torch.Tensor) -> torch.Tensor:
    w32 = w.detach().float()
    return fake_quant_u8(w, w32.amin(), w32.amax())


@torch.no_grad()
def fold_and_cle_into_identity_bn(model: nn.Module, dead_var_thr: float = 1e-8, cle_sweeps: int = 20) -> float:
    """Fold BN + CLE on a copy, write equalized folded weights into `model` with frozen identity BN.
    Fuses any QARepBlock in place first so every 3x3 layer gets CLE + QAT observers.
    Returns max abs output diff vs the folded+CLE reference on a deterministic random probe."""
    was_train = model.training
    model.eval()
    dev = next(model.parameters()).device

    if any(isinstance(m, (QARepBlock, QARepDWPWBlock)) for m in model.modules()):
        fuse_qarep_for_qat(model, dead_var_thr=dead_var_thr)

    # Reference: exact export_deploy fold_bn + equalize_cross_layer
    ref = copy.deepcopy(model).eval()
    fold_bn(ref, dead_var_thr=dead_var_thr)
    if cle_sweeps > 0:
        equalize_cross_layer(ref, sweeps=cle_sweeps)

    # Copy fused+CLE conv weights/biases back into model with identity BN
    def _set_identity_bn(bn: nn.BatchNorm2d, bias: torch.Tensor):
        bn.weight.data.fill_(1.0)
        bn.bias.data.copy_(bias)
        bn.running_mean.data.zero_()
        bn.running_var.data.fill_(1.0 - float(bn.eps))
        bn.weight.requires_grad_(False)
        bn.bias.requires_grad_(True)
        bn.eval()

    ref_mods = dict(ref.named_modules())
    for name, mod in model.named_modules():
        if isinstance(mod, ConvBNReLU) and isinstance(mod.bn, nn.BatchNorm2d):
            rc = ref_mods[name].conv
            mod.conv.weight.data.copy_(rc.weight.data)
            _set_identity_bn(mod.bn, rc.bias.data if rc.bias is not None else torch.zeros_like(mod.bn.bias))
        elif isinstance(mod, nn.Sequential):
            rm = ref_mods[name]
            for i in range(len(mod) - 1):
                if isinstance(mod[i], nn.Conv2d) and isinstance(mod[i + 1], nn.BatchNorm2d):
                    rc = rm[i]
                    mod[i].weight.data.copy_(rc.weight.data)
                    _set_identity_bn(mod[i + 1], rc.bias.data if rc.bias is not None else torch.zeros_like(mod[i + 1].bias))
        elif isinstance(mod, YOLOXDecoupledHead):
            rh = ref_mods[name]
            for attr in ("reg_pred", "obj_pred", "cls_pred"):
                getattr(mod, attr).weight.data.copy_(getattr(rh, attr).weight.data)
                getattr(mod, attr).bias.data.copy_(getattr(rh, attr).bias.data)

    gen = torch.Generator(device="cpu").manual_seed(0)
    probe = torch.rand(2, 3, 256, 320, generator=gen).to(dev)
    diff = float((model(probe) - ref(probe)).abs().max().item())
    if was_train:
        model.train()
    freeze_bn_eval(model)
    return diff


def freeze_bn_eval(model: nn.Module):
    """Keep every BatchNorm2d in eval mode (call after `model.train()` every epoch during QAT)."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def is_identity_bn(bn: nn.BatchNorm2d) -> bool:
    """True when a BatchNorm2d is in folded-identity QAT state (weight==1, running_mean==0, running_var==1-eps)."""
    return (
        torch.allclose(bn.weight.data.float(), torch.ones_like(bn.weight.data, dtype=torch.float32), atol=1e-4)
        and torch.allclose(bn.running_mean.data.float(), torch.zeros_like(bn.running_mean.data, dtype=torch.float32), atol=1e-4)
        and torch.allclose(bn.running_var.data.float(), torch.full_like(bn.running_var.data, 1.0 - float(bn.eps), dtype=torch.float32), atol=1e-3)
    )


@torch.no_grad()
def unfold_identity_bn_exact(model: nn.Module, batch_iter, device, max_batches: int = 16) -> tuple:
    """Algebraically convert frozen identity-BN layers back into live trainable BatchNorm2d layers with ZERO
    function change at eval time:
      given y = z + b_old, measure channel (mu, var) of z over real camera batches, then set:
        running_mean = mu, running_var = max(var, 1e-4),
        weight = sqrt(running_var + eps), bias = b_old + mu, weight.requires_grad_(True).
    Returns (n_unfolded, max_abs_diff_on_probe)."""
    targets = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d) and is_identity_bn(m)]
    if not targets:
        return 0, 0.0
    was_train = model.training
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(0)
    probe = torch.rand(2, 3, 256, 320, generator=gen).to(device)
    ref_out = model(probe).clone()

    stats = {n: [None, None, 0] for n, _ in targets}
    handles = []

    def _make_hook(name):
        def _hook(_mod, inp):
            z = inp[0].detach().to(torch.float64)
            s = z.sum(dim=(0, 2, 3))
            ss = (z * z).sum(dim=(0, 2, 3))
            cnt = z.shape[0] * z.shape[2] * z.shape[3]
            st = stats[name]
            if st[0] is None:
                st[0], st[1], st[2] = s, ss, cnt
            else:
                st[0] += s
                st[1] += ss
                st[2] += cnt
        return _hook

    for n, m in targets:
        handles.append(m.register_forward_pre_hook(_make_hook(n)))
    try:
        n_b = 0
        for imgs in batch_iter:
            model(imgs.to(device))
            n_b += 1
            if n_b >= max_batches:
                break
    finally:
        for h in handles:
            h.remove()

    n_done = 0
    for n, m in targets:
        s, ss, cnt = stats[n]
        if cnt == 0:
            continue
        mu = (s / cnt).to(dtype=m.running_mean.dtype)
        var = ((ss / cnt) - (s / cnt) ** 2).clamp(min=1e-4).to(dtype=m.running_var.dtype)
        b_old = m.bias.data.clone()
        m.running_mean.data.copy_(mu)
        m.running_var.data.copy_(var)
        m.weight.data.copy_(torch.sqrt(var.float() + float(m.eps)).to(dtype=m.weight.dtype))
        m.bias.data.copy_(b_old + mu.to(dtype=m.bias.dtype))
        m.weight.requires_grad_(True)
        m.bias.requires_grad_(True)
        n_done += 1

    diff = float((model(probe) - ref_out).abs().max().item())
    if was_train:
        model.train()
    return n_done, diff


class _ActObserverHook:
    """Activation observer + per-tensor UINT8 STE fake-quant.
    mode='ema'    : EMA min/max (moving_average behavior; proven zero DarkFace drift on stock_s4deep).
    mode='normal' : running min/max envelope matching Acuity `--algorithm normal` (with gentle epoch decay support)."""
    def __init__(self, model: nn.Module, nonneg: bool = False, momentum: float = 0.02, warmup_steps: int = 50, mode: str = "ema"):
        if mode not in ("ema", "normal"):
            raise ValueError(f"unsupported QAT observer mode: {mode}")
        self.model_ref = weakref.ref(model)
        self.nonneg = nonneg
        self.momentum = momentum
        self.warmup_steps = warmup_steps
        self.mode = mode
        self.steps = 0
        self.r_min = None
        self.r_max = None

    def state_dict(self):
        return {"steps": self.steps, "r_min": self.r_min, "r_max": self.r_max, "mode": self.mode}

    def load_state_dict(self, state):
        self.steps = state["steps"]
        self.r_min, self.r_max = state["r_min"], state["r_max"]
        if "mode" in state:
            self.mode = state["mode"]

    def decay_envelope(self, factor: float = 0.995):
        """Gentle per-epoch envelope decay for mode='normal' so early training outliers don't pin the range forever."""
        if self.mode == "normal" and self.r_min is not None:
            self.r_min = self.r_min * factor
            self.r_max = self.r_max * factor

    def __call__(self, _mod, _inp, out):
        if not isinstance(out, torch.Tensor):
            return out
        model = self.model_ref()
        training = model is not None and model.training
        lo, hi = self.r_min, self.r_max
        with torch.no_grad():
            if training or lo is None:
                o32 = out.detach().float()
                b_min = torch.zeros((), device=out.device, dtype=torch.float32) if self.nonneg else o32.amin()
                b_max = o32.amax()
                if lo is None:
                    lo, hi = b_min, b_max
                elif self.mode == "normal":
                    lo = torch.minimum(lo, b_min)
                    hi = torch.maximum(hi, b_max)
                else:
                    m = max(self.momentum, 1.0 / (self.steps + 1)) if self.steps < self.warmup_steps else self.momentum
                    lo = (1.0 - m) * lo + m * b_min
                    hi = (1.0 - m) * hi + m * b_max
            if training:
                self.r_min, self.r_max = lo, hi
                self.steps += 1
        return fake_quant_u8(out, lo, hi)


def decay_qat_observers(qinfo: dict, factor: float = 0.995):
    """Apply gentle per-epoch range decay to all 'normal'-mode observers."""
    obs_map = qinfo.get("observers", {})
    it = obs_map.values() if isinstance(obs_map, dict) else obs_map
    for obs in it:
        obs.decay_envelope(factor)


def attach_qat_u8(model: nn.Module, act_momentum: float = 0.02, mode: str = "ema") -> dict:
    """Attach per-tensor UINT8 weight + activation fake-quant to `model` in place (call AFTER ModelEMA!).
    Does not add or rename any parameter/buffer keys in `state_dict`."""
    n_w = 0
    handles = []
    observers = {}

    # 1. Weight fake-quant on every Conv2d (bound forward override -> zero state_dict changes)
    def _qconv_forward(self, x):
        return F.conv2d(x, fake_quant_weight_u8(self.weight), self.bias,
                        self.stride, self.padding, self.dilation, self.groups)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            m.forward = types.MethodType(_qconv_forward, m)
            n_w += 1

    def observe(name: str, mod: nn.Module, nonneg: bool):
        obs = _ActObserverHook(model, nonneg=nonneg, momentum=act_momentum, mode=mode)
        observers[name] = obs
        handles.append(mod.register_forward_hook(obs))

    # 2. Activation fake-quant matching Acuity graph boundaries
    for name, m in model.named_modules():
        if isinstance(m, ConvBNReLU):
            observe(name, m, nonneg=True)
        elif isinstance(m, ShuffleUnit):
            prefix = f"{name}." if name else ""
            for branch in ("branch1", "branch2"):
                br = getattr(m, branch)
                if not isinstance(br, nn.Sequential):
                    continue
                for i, sub in enumerate(br):
                    if isinstance(sub, nn.ReLU):
                        observe(f"{prefix}{branch}.{i}", sub, nonneg=True)
                    elif isinstance(sub, nn.BatchNorm2d) and (i + 1 >= len(br) or not isinstance(br[i + 1], nn.ReLU)):
                        observe(f"{prefix}{branch}.{i}", sub, nonneg=False)
            observe(name, m, nonneg=True)
        elif isinstance(m, YOLOXDecoupledHead):
            prefix = f"{name}." if name else ""
            for attr in ("reg_pred", "obj_pred", "cls_pred"):
                observe(f"{prefix}{attr}", getattr(m, attr), nonneg=False)

    return {"n_weight_convs": n_w, "n_act_hooks": len(observers), "handles": handles, "observers": observers, "mode": mode}
