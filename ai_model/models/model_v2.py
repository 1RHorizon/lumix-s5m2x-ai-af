"""S5M2X hm_d_nw_2nd Contract-Exact Architecture (per reports 470/475/476):
  - Input:  [B, 3, 256, 320] (Acuity/TIM-VX adds 2-input NV12 pre_process_nv12_copy_U8toU8)
  - Backbone: ShuffleNetV2 1.0x (ReLU, channels 24 / 116 / 232 / 464, out_stages=[2,3,4])
  - Neck:   Lightweight PAN (96ch, ReLU, nearest 2x upsample)
  - Head:   YOLOX Decoupled Head -> [B, 1680, 7]
            channels = [dx, dy, log(w/stride), log(h/stride), obj_logit, cls_body_logit, cls_head_logit]
            anchors  = stride 8 (32x40=1280) + stride 16 (16x20=320) + stride 32 (8x10=80) = 1680
V2.7 arch presets (ARCH_PRESETS / resolve_arch, stored expanded in the ckpt "arch" dict; {} = the model above):
  stock  the stock 2nd-slot topology (decoded from 51_hm_d_nw_2nd.bin NN instructions): stem 48, stages 96/192/384,
         CSP neck with 5x5 dw (96ch), per scale 1x1 96->64 + the same 64-ch YOLOX head; 826,464 conv weights, 296.9M MACs
  c96    stage widths 96/232/464 (stage2 fits the 128 KiB VIP SRAM); stage depths via "depths" (s3 / s4 block counts)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def channel_shuffle(x: torch.Tensor, c: int, h: int, w: int) -> torch.Tensor:
    x = x.reshape(-1, 2, c // 2, h, w)
    x = x.permute(0, 2, 1, 3, 4).contiguous()
    return x.reshape(-1, c, h, w)


class ConvBNReLU(nn.Module):
    def __init__(self, c1, c2, k=3, s=1, p=None, g=1):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ShuffleUnit(nn.Module):
    def __init__(self, inp: int, oup: int, stride: int, out_hw: tuple):
        super().__init__()
        self.stride = stride
        self.oup = oup
        self.branch_c = oup // 2
        self.out_hw = out_hw
        branch_c = oup // 2
        if stride > 1:
            self.branch1 = nn.Sequential(
                nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False),
                nn.BatchNorm2d(inp),
                nn.Conv2d(inp, branch_c, 1, 1, 0, bias=False),
                nn.BatchNorm2d(branch_c),
                nn.ReLU(inplace=True),
            )
            b2_in = inp
        else:
            self.branch1 = nn.Identity()
            b2_in = branch_c

        self.branch2 = nn.Sequential(
            nn.Conv2d(b2_in, branch_c, 1, 1, 0, bias=False),
            nn.BatchNorm2d(branch_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_c, branch_c, 3, stride, 1, groups=branch_c, bias=False),
            nn.BatchNorm2d(branch_c),
            nn.Conv2d(branch_c, branch_c, 1, 1, 0, bias=False),
            nn.BatchNorm2d(branch_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride == 1:
            x1, x2 = torch.split(x, [self.branch_c, self.branch_c], dim=1)
            out = torch.cat([x1, self.branch2(x2)], dim=1)
        else:
            out = torch.cat([self.branch1(x), self.branch2(x)], dim=1)
        return channel_shuffle(out, self.oup, self.out_hw[0], self.out_hw[1])


class DSConv(nn.Module):
    def __init__(self, c1, c2, k=3, s=1):
        super().__init__()
        self.dw = ConvBNReLU(c1, c1, k=k, s=s, g=c1)
        self.pw = ConvBNReLU(c1, c2, k=1, s=1, p=0)

    def forward(self, x):
        return self.pw(self.dw(x))


class CSP(nn.Module):
    """Stock neck block (51_hm_d_nw_2nd.bin layers 94-99): 1x1 2c->c/2 -> 1x1 c/2->c/2 -> dw5x5 -> 1x1 c/2->c/2 |
    shortcut 1x1 2c->c/2 | concat -> 1x1 c->c. ReLU on every conv and this wiring = the file's NN / TP addresses
    (compiler/stock_dag_check.py)."""
    def __init__(self, c=96):
        super().__init__()
        h = c // 2
        self.a, self.b = ConvBNReLU(2 * c, h, 1, p=0), ConvBNReLU(h, h, 1, p=0)
        self.dw, self.d = ConvBNReLU(h, h, 5, g=h), ConvBNReLU(h, h, 1, p=0)
        self.s, self.o = ConvBNReLU(2 * c, h, 1, p=0), ConvBNReLU(c, c, 1, p=0)

    def forward(self, x):
        return self.o(torch.cat([self.d(self.dw(self.b(self.a(x)))), self.s(x)], 1))


class YOLOXDecoupledHead(nn.Module):
    """Per-scale decoupled box + obj/cls head -> [B, 7, H*W]
    Order: [dx, dy, log(w/s), log(h/s), obj_logit, body_logit, head_logit]
    sigmoid_out (deploy only, see to_firmware): obj/body/head as probabilities, the firmware decoder does not apply sigmoid.
    """
    sigmoid_out = False
    def __init__(self, c_in: int, c_mid: int = 96, num_classes: int = 2):
        super().__init__()
        self.reg_convs = nn.Sequential(DSConv(c_in, c_mid), DSConv(c_mid, c_mid))
        self.cls_convs = nn.Sequential(DSConv(c_in, c_mid), DSConv(c_mid, c_mid))
        self.reg_pred = nn.Conv2d(c_mid, 4, 1)
        self.obj_pred = nn.Conv2d(c_mid, 1, 1)
        self.cls_pred = nn.Conv2d(c_mid, num_classes, 1)

        prior = -math.log((1.0 - 0.01) / 0.01)
        nn.init.constant_(self.obj_pred.bias, prior)
        nn.init.constant_(self.cls_pred.bias, prior)
        nn.init.zeros_(self.reg_pred.bias)

    def forward(self, x: torch.Tensor, n_anchors: int) -> torch.Tensor:
        rf = self.reg_convs(x)
        cf = self.cls_convs(x)
        reg = self.reg_pred(rf)
        obj = self.obj_pred(rf)
        cls = self.cls_pred(cf)
        if self.sigmoid_out:
            obj, cls = torch.sigmoid(obj), torch.sigmoid(cls)
        return torch.cat([reg, obj, cls], dim=1).reshape(-1, 5 + cls.shape[1], n_anchors)


# ShuffleNetV2 stage widths (stem 24 for all). 1.0x is the deployed contract; wider ones are KD teachers only (V2.5).
SHUFFLE_WIDTHS = {0.5: (48, 96, 192), 1.0: (116, 232, 464), 1.5: (176, 352, 704), 2.0: (244, 488, 976)}
DEPTHS = (4, 8, 4)  # ShuffleUnits per stage (1 stride-2 + n-1 stride-1)
ARCH_PRESETS = {"stock": {"stem": 48, "widths": [96, 192, 384], "neck": "csp"}, "c96": {"widths": [96, 232, 464]}}
STOCK_CONV_WEIGHTS, STOCK_NOMINAL_MACS = 826_464, 296_920_320  # stock 2nd slot, from its NN instructions


def resolve_arch(preset: str = "", width: float = 1.0, fp: int = 64, widths=None, s3: int = None, s4: int = None) -> dict:
    """The ckpt "arch" dict (kwargs of S5M2XShuffleYOLOX). {} = the deployed contract model (no "arch" key saved, as
    before). V2.5 width/fp keep their old form {"width", "fp"}; presets and overrides are stored expanded (lists),
    so a ckpt never depends on a preset definition."""
    arch = {} if (width, fp) == (1.0, 64) else {"width": width, "fp": fp}
    if preset:
        arch.update({k: list(v) if isinstance(v, (list, tuple)) else v for k, v in ARCH_PRESETS[preset].items()})
    if widths:
        arch["widths"] = [int(c) for c in widths]
    d = list(arch.get("depths", DEPTHS))
    d[1], d[2] = s3 or d[1], s4 or d[2]
    if tuple(d) != DEPTHS:
        arch["depths"] = d
    return arch


def conv_stats(model: nn.Module) -> dict:
    """Conv weight count (no bias / BN) and nominal MACs at 256x320, the numbers the stock comparison uses."""
    macs = [0]

    def hook(mod, i, o):
        macs[0] += o.shape[2] * o.shape[3] * mod.kernel_size[0] * mod.kernel_size[1] * mod.in_channels // mod.groups * mod.out_channels
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    hs = [m.register_forward_hook(hook) for m in convs]
    was = model.training
    with torch.no_grad():
        model.eval()(torch.zeros(1, 3, 256, 320, device=next(model.parameters()).device))
    model.train(was)
    for h in hs:
        h.remove()
    return {"conv_weights": sum(m.weight.numel() for m in convs), "nominal_macs": macs[0],
            "dw_weights": sum(m.weight.numel() for m in convs if m.groups > 1)}


def prunable_convs(model: nn.Module, dw: bool = False) -> list:
    """(name, conv) pruned by train_v2 --prune-target: every dense (groups 1) conv except the 3x3 stem (648 weights, the
    only view of the RGB input) and the reg / obj / cls prediction convs (1,365 weights; they write the output the obj
    shift is calibrated on). Depthwise convs stay dense unless dw=True (--prune-dw): 3.8% of the weights with only 9 (25)
    taps per channel, the most pruning-sensitive layers; pruning them too would save a further 17 / 36 KB at 30 / 50%
    on c96 s4=5 / s4=7 (size probe), so it is an A/B option when the slot is binding."""
    first = next(n for n, m in model.named_modules() if isinstance(m, nn.Conv2d))
    return [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d) and (m.groups == 1 or dw) and n != first
            and not n.endswith(("reg_pred", "obj_pred", "cls_pred"))]


class S5M2XShuffleYOLOX(nn.Module):
    def __init__(self, num_classes: int = 2, fp: int = 64, width: float = 1.0, widths=None, depths=None, stem: int = 24,
                 neck: str = "pan", neck_c: int = 96):
        super().__init__()
        # ShuffleNetV2 1.0x: stem(24) -> s2(116, stride 8) -> s3(232, stride 16) -> s4(464, stride 32)
        # width != 1.0 (V2.5 teacher, e.g. 2.0x + fp=128 = 3.9M params): same strides / anchor grid / [B,1680,7] output.
        # V2.7 (resolve_arch): widths / depths / stem override, neck "csp" = the stock 2nd-slot neck + head stems.
        # Defaults construct the same modules in the same order as before (same state_dict, same seeded init).
        c2, c3, c4 = widths or SHUFFLE_WIDTHS.get(width) or tuple(4 * max(1, int(round(c * width / 4))) for c in (116, 232, 464))
        d2, d3, d4 = depths or DEPTHS
        if neck not in ("pan", "csp"):
            raise ValueError(f"neck {neck!r}")
        self.neck = neck
        self.conv1 = ConvBNReLU(3, stem, k=3, s=2)             # 128x160
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)    # 64x80

        self.stage2 = nn.Sequential(
            ShuffleUnit(stem, c2, 2, (32, 40)),                          # 32x40 (stride 8)
            *[ShuffleUnit(c2, c2, 1, (32, 40)) for _ in range(d2 - 1)],
        )
        self.stage3 = nn.Sequential(
            ShuffleUnit(c2, c3, 2, (16, 20)),                            # 16x20 (stride 16)
            *[ShuffleUnit(c3, c3, 1, (16, 20)) for _ in range(d3 - 1)],
        )
        self.stage4 = nn.Sequential(
            ShuffleUnit(c3, c4, 2, (8, 10)),                             # 8x10 (stride 32)
            *[ShuffleUnit(c4, c4, 1, (8, 10)) for _ in range(d4 - 1)],
        )
        if neck == "csp":  # stock: laterals -> neck_c, CSP top-down (20x16, 40x32), 5x5-dw s2 + CSP bottom-up, 1x1 -> fp
            self.lat2, self.lat3, self.lat4 = (ConvBNReLU(c, neck_c, k=1, p=0) for c in (c2, c3, c4))
            self.csp_td4, self.csp_td3, self.csp_bu4, self.csp_bu5 = (CSP(neck_c) for _ in range(4))
            self.down3, self.down4 = (nn.Sequential(ConvBNReLU(neck_c, neck_c, 5, 2, g=neck_c), ConvBNReLU(neck_c, neck_c, 1, p=0))
                                      for _ in range(2))
            self.hstem8, self.hstem16, self.hstem32 = (ConvBNReLU(neck_c, fp, k=1, p=0) for _ in range(3))
            self.head8, self.head16, self.head32 = (YOLOXDecoupledHead(fp, fp, num_classes) for _ in range(3))
            return

        # PAN neck (96ch)
        self.lat2 = ConvBNReLU(c2, fp, k=1, p=0)
        self.lat3 = ConvBNReLU(c3, fp, k=1, p=0)
        self.lat4 = ConvBNReLU(c4, fp, k=1, p=0)

        self.td3 = DSConv(fp * 2, fp)
        self.td2 = DSConv(fp * 2, fp)
        self.bu3_down = DSConv(fp, fp, s=2)
        self.bu3 = DSConv(fp * 2, fp)
        self.bu4_down = DSConv(fp, fp, s=2)
        self.bu4 = DSConv(fp * 2, fp)

        self.head8 = YOLOXDecoupledHead(fp, fp, num_classes)
        self.head16 = YOLOXDecoupledHead(fp, fp, num_classes)
        self.head32 = YOLOXDecoupledHead(fp, fp, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.conv1(x))
        c2 = self.stage2(x)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)
        if self.neck == "csp":
            return self._forward_csp(c2, c3, c4)

        p4 = self.lat4(c4)
        p3 = self.td3(torch.cat([self.lat3(c3), F.interpolate(p4, scale_factor=2, mode="nearest")], dim=1))
        p2 = self.td2(torch.cat([self.lat2(c2), F.interpolate(p3, scale_factor=2, mode="nearest")], dim=1))

        n3 = self.bu3(torch.cat([p3, self.bu3_down(p2)], dim=1))
        n4 = self.bu4(torch.cat([p4, self.bu4_down(n3)], dim=1))

        o8 = self.head8(p2, 1280)
        o16 = self.head16(n3, 320)
        o32 = self.head32(n4, 80)
        out = torch.cat([o8, o16, o32], dim=2)        # [B, 7, 1680]
        return out.permute(0, 2, 1).contiguous()      # [B, 1680, 7] -> NBG [7, 1680, 1]

    def _forward_csp(self, c2, c3, c4):
        l2, l3, l4 = self.lat2(c2), self.lat3(c3), self.lat4(c4)
        # concat order = the stock file's (its concat layers 93 / 101): upsampled tensor first, lateral second
        p4 = self.csp_td4(torch.cat([F.interpolate(l4, scale_factor=2, mode="nearest"), l3], dim=1))
        p3 = self.csp_td3(torch.cat([F.interpolate(p4, scale_factor=2, mode="nearest"), l2], dim=1))
        n4 = self.csp_bu4(torch.cat([self.down3(p3), p4], dim=1))
        n5 = self.csp_bu5(torch.cat([self.down4(n4), l4], dim=1))
        out = torch.cat([self.head8(self.hstem8(p3), 1280), self.head16(self.hstem16(n4), 320),
                         self.head32(self.hstem32(n5), 80)], dim=2)
        return out.permute(0, 2, 1).contiguous()


@torch.no_grad()
def to_firmware(model: "S5M2XShuffleYOLOX", grid_off: float, obj_shift: float) -> "S5M2XShuffleYOLOX":
    """In place: make the [B,1680,7] output what the V2.7 decoder reads (docs/S5M2X-V27-NPU-DECODE-CONTRACT.md).
    reg bias[0:2] += grid_off: training decodes (g + grid_off + dx) * s, firmware (g + dx) * s (legacy 0.5, V2.3 0).
    obj bias += obj_shift: export-time calibration that puts HardNeg FP/img 0.10 at the fixed score threshold 0.15
    (c* from audit/fw_sim.py). Sigmoid on obj/body/head inside the graph. All exact; same as fw_sim Firmware.export."""
    for h in (model.head8, model.head16, model.head32):
        h.reg_pred.bias[0:2] += grid_off
        h.obj_pred.bias += obj_shift
        h.sigmoid_out = True
    return model.eval()


@torch.no_grad()
def fold_bn(model: "S5M2XShuffleYOLOX", dead_var_thr: float = 1e-8) -> "S5M2XShuffleYOLOX":
    """In place (eval): fold every BatchNorm2d into the conv before it, BN -> Identity. Exact (Acuity folds them anyway).
    Channels with running_var < dead_var_thr are identically constant (dead); zeroing gamma before fusion prevents
    1/sqrt(eps) (~316x) folded weight spikes that wreck per-tensor UINT8 quantization while preserving output exactness."""
    from torch.nn.utils.fusion import fuse_conv_bn_eval
    model.eval()

    def _safe_fuse(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
        dead = bn.running_var < dead_var_thr
        if dead.any():
            with torch.no_grad():
                bn.weight.data[dead] = 0.0
        return fuse_conv_bn_eval(conv, bn)

    for mod in model.modules():
        if isinstance(mod, ConvBNReLU) and isinstance(mod.bn, nn.BatchNorm2d):
            mod.conv, mod.bn = _safe_fuse(mod.conv, mod.bn), nn.Identity()
        elif isinstance(mod, nn.Sequential):
            for i in range(len(mod) - 1):
                if isinstance(mod[i], nn.Conv2d) and isinstance(mod[i + 1], nn.BatchNorm2d):
                    mod[i], mod[i + 1] = _safe_fuse(mod[i], mod[i + 1]), nn.Identity()
    return model


@torch.no_grad()
def equalize_cross_layer(model: "S5M2XShuffleYOLOX", sweeps: int = 20) -> list:
    """In place, after fold_bn: cross-layer equalization (Nagel et al. 2019, data-free quantization) for per-tensor UINT8
    weights. For consecutive convs joined by identity or ReLU (positively homogeneous), out channel i of conv1 is scaled
    by 1/s_i and in channel i of conv2 by s_i, s_i = sqrt(r1_i / r2_i), so both per-channel weight ranges become
    sqrt(r1_i * r2_i); the network function is unchanged. Pairs: ShuffleUnit branch2 pw->ReLU->dw and dw->pw, branch1
    dw->pw, DSConv dw->ReLU->pw, head DSConv pw->ReLU->next dw, last head pw->ReLU->{reg,obj}_pred / cls_pred;
    neck "csp" also: CSP 1x1->1x1->dw5x5->1x1 chain, 5x5-dw downsample dw->pw, head stem 1x1->ReLU->both head dws.
    Returns the pairs as (conv1, [conv2, ...])."""
    pairs = []
    for u in model.modules():
        if isinstance(u, ShuffleUnit):
            pairs += [(u.branch2[0], [u.branch2[3]]), (u.branch2[3], [u.branch2[5]])]
            if u.stride > 1:
                pairs.append((u.branch1[0], [u.branch1[2]]))
        elif isinstance(u, DSConv):
            pairs.append((u.dw.conv, [u.pw.conv]))
        elif isinstance(u, YOLOXDecoupledHead):
            pairs += [(u.reg_convs[0].pw.conv, [u.reg_convs[1].dw.conv]), (u.cls_convs[0].pw.conv, [u.cls_convs[1].dw.conv]),
                      (u.reg_convs[1].pw.conv, [u.reg_pred, u.obj_pred]), (u.cls_convs[1].pw.conv, [u.cls_pred])]
        elif isinstance(u, CSP):
            pairs += [(u.a.conv, [u.b.conv]), (u.b.conv, [u.dw.conv]), (u.dw.conv, [u.d.conv])]
    if getattr(model, "neck", "pan") == "csp":
        pairs += [(d[0].conv, [d[1].conv]) for d in (model.down3, model.down4)]
        pairs += [(s.conv, [h.reg_convs[0].dw.conv, h.cls_convs[0].dw.conv])
                  for s, h in ((model.hstem8, model.head8), (model.hstem16, model.head16), (model.hstem32, model.head32))]
    dw = lambda c: c.groups > 1 and c.groups == c.in_channels
    in_rng = lambda c: c.weight.abs().flatten(1).max(1).values if dw(c) else c.weight.abs().transpose(0, 1).flatten(1).max(1).values
    for _ in range(sweeps):
        for c1, c2s in pairs:
            r1 = c1.weight.abs().flatten(1).max(1).values
            r2 = torch.stack([in_rng(c) for c in c2s]).max(0).values
            s = torch.sqrt(r1 / r2.clamp(min=1e-8)).clamp(1e-3, 1e3)
            s = torch.where((r1 > 0) & (r2 > 0), s, torch.ones_like(s))
            c1.weight.div_(s.view(-1, 1, 1, 1))
            if c1.bias is not None:
                c1.bias.div_(s)
            for c in c2s:
                c.weight.mul_(s.view(-1, 1, 1, 1) if dw(c) else s.view(1, -1, 1, 1))
    return pairs


if __name__ == "__main__":
    for name, arch in (("default", {}), ("stock", resolve_arch("stock")), ("c96", resolve_arch("c96")),
                       ("c96_s4_5", resolve_arch("c96", s4=5)), ("c96_s4_7", resolve_arch("c96", s4=7))):
        mm = S5M2XShuffleYOLOX(num_classes=2, **arch).eval()
        st = conv_stats(mm)
        print(f"{name:9s} {arch} params={sum(p.numel() for p in mm.parameters()):,} conv_weights={st['conv_weights']:,} "
              f"MACs={st['nominal_macs'] / 1e6:.1f}M out={tuple(mm(torch.zeros(1, 3, 256, 320)).shape)}")
        if name == "stock":
            assert (st["conv_weights"], st["nominal_macs"]) == (STOCK_CONV_WEIGHTS, STOCK_NOMINAL_MACS), st
    m = S5M2XShuffleYOLOX(num_classes=2, fp=64).eval()
    n = sum(p.numel() for p in m.parameters())
    y = m(torch.randn(1, 3, 256, 320))
    print(f"S5M2XShuffleYOLOX: params={n:,} ({n/1e6:.2f}M) | out={tuple(y.shape)}")
    torch.onnx.export(m, torch.randn(1, 3, 256, 320), "v2_arch_check.onnx",
                      input_names=["input"], output_names=["uid_1_out_0"],
                      opset_version=11, do_constant_folding=True, dynamo=False)
