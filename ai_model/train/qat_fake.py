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
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_v2 import ConvBNReLU, ShuffleUnit, YOLOXDecoupledHead, equalize_cross_layer, fold_bn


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
    Returns max abs output diff vs the folded+CLE reference on a deterministic random probe."""
    was_train = model.training
    model.eval()
    dev = next(model.parameters()).device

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


class _ActObserverHook:
    """EMA min/max activation observer + per-tensor UINT8 STE fake-quant (mirrors Acuity moving_average)."""
    def __init__(self, nonneg: bool = False, momentum: float = 0.02, warmup_steps: int = 50):
        self.nonneg = nonneg
        self.momentum = momentum
        self.warmup_steps = warmup_steps
        self.steps = 0
        self.r_min = None
        self.r_max = None

    def __call__(self, _mod, _inp, out):
        if not isinstance(out, torch.Tensor):
            return out
        with torch.no_grad():
            o32 = out.detach().float()
            b_min = torch.zeros((), device=out.device, dtype=torch.float32) if self.nonneg else o32.amin()
            b_max = o32.amax()
            if self.r_min is None:
                self.r_min, self.r_max = b_min, b_max
            else:
                m = max(self.momentum, 1.0 / (self.steps + 1)) if self.steps < self.warmup_steps else self.momentum
                self.r_min = (1.0 - m) * self.r_min + m * b_min
                self.r_max = (1.0 - m) * self.r_max + m * b_max
            self.steps += 1
        return fake_quant_u8(out, self.r_min, self.r_max)


def attach_qat_u8(model: nn.Module, act_momentum: float = 0.02) -> dict:
    """Attach per-tensor UINT8 weight + activation fake-quant to `model` in place (call AFTER ModelEMA!).
    Does not add or rename any parameter/buffer keys in `state_dict`."""
    n_w, n_a = 0, 0
    handles = []

    # 1. Weight fake-quant on every Conv2d (bound forward override -> zero state_dict changes)
    def _qconv_forward(self, x):
        return F.conv2d(x, fake_quant_weight_u8(self.weight), self.bias,
                        self.stride, self.padding, self.dilation, self.groups)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            m.forward = types.MethodType(_qconv_forward, m)
            n_w += 1

    # 2. Activation fake-quant matching Acuity graph boundaries
    for m in model.modules():
        if isinstance(m, ConvBNReLU):
            handles.append(m.register_forward_hook(_ActObserverHook(nonneg=True, momentum=act_momentum)))
            n_a += 1
        elif isinstance(m, ShuffleUnit):
            # Non-ReLU depthwise BN outputs + ReLU outputs inside branch1/branch2
            for br in (m.branch1, m.branch2):
                if not isinstance(br, nn.Sequential):
                    continue
                for i, sub in enumerate(br):
                    if isinstance(sub, nn.ReLU):
                        handles.append(sub.register_forward_hook(_ActObserverHook(nonneg=True, momentum=act_momentum)))
                        n_a += 1
                    elif isinstance(sub, nn.BatchNorm2d) and (i + 1 >= len(br) or not isinstance(br[i + 1], nn.ReLU)):
                        handles.append(sub.register_forward_hook(_ActObserverHook(nonneg=False, momentum=act_momentum)))
                        n_a += 1
            # Concat + channel_shuffle boundary
            handles.append(m.register_forward_hook(_ActObserverHook(nonneg=True, momentum=act_momentum)))
            n_a += 1
        elif isinstance(m, YOLOXDecoupledHead):
            for attr in ("reg_pred", "obj_pred", "cls_pred"):
                handles.append(getattr(m, attr).register_forward_hook(_ActObserverHook(nonneg=False, momentum=act_momentum)))
                n_a += 1

    return {"n_weight_convs": n_w, "n_act_hooks": n_a, "handles": handles}
