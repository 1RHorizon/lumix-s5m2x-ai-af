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


class QARepBlock(nn.Module):
    """Quantization-Aware RepVGG Post-BN block (Chu et al., 2022):
      train:  ReLU(post_bn(bn3(conv3x3(x)) + conv1x1(x) + x))
      deploy: algebraically folds into a single 3x3 Conv + ReLU (0 extra ops/bytes/cycles on VIPNano-DI).
    No pre-sum BN on 1x1 or identity branch -> bounded variance & clean per-tensor UINT8 quantization."""
    def __init__(self, c: int):
        super().__init__()
        self.c = c
        self.conv3 = nn.Conv2d(c, c, 3, 1, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(c)
        self.conv1 = nn.Conv2d(c, c, 1, 1, 0, bias=True)
        self.post_bn = nn.BatchNorm2d(c)
        self.act = nn.ReLU(inplace=True)
        nn.init.zeros_(self.conv1.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.post_bn(self.bn3(self.conv3(x)) + self.conv1(x) + x))

    @torch.no_grad()
    def to_fused_conv_bn_relu(self, dead_var_thr: float = 1e-8) -> ConvBNReLU:
        from torch.nn.utils.fusion import fuse_conv_bn_eval
        self.eval()
        c3 = fuse_conv_bn_eval(self.conv3, self.bn3)
        w = c3.weight.clone()
        b = c3.bias.clone()
        w[:, :, 1:2, 1:2] += self.conv1.weight
        b += self.conv1.bias
        idx = torch.arange(self.c, device=w.device)
        w[idx, idx, 1, 1] += 1.0
        merged = nn.Conv2d(self.c, self.c, 3, 1, 1, bias=True).to(w.device, dtype=w.dtype).eval()
        merged.weight.copy_(w)
        merged.bias.copy_(b)
        dead = self.post_bn.running_var < dead_var_thr
        if dead.any():
            self.post_bn.weight.data[dead] = 0.0
        fused = fuse_conv_bn_eval(merged, self.post_bn)
        out = ConvBNReLU(self.c, self.c, k=3, s=1, p=1)
        out.conv = fused
        out.bn = nn.Identity()
        return out


class QARepDW(nn.Module):
    """Quantization-Aware RepDepthwise 3x3 Post-BN block (MobileOne + QARepVGG):
      train:  ReLU(post_bn(bn3(dw3x3(x)) + dw1x1(x) + x))
      deploy: algebraically folds into a single 3x3 DW Conv + ReLU (0 extra ops/Add/Shuffle on VIPNano-DI)."""
    def __init__(self, c: int, k: int = 3):
        super().__init__()
        self.c = c
        self.k = k
        self.dw3 = nn.Conv2d(c, c, k, 1, k // 2, groups=c, bias=False)
        self.bn3 = nn.BatchNorm2d(c)
        self.dw1 = nn.Conv2d(c, c, 1, 1, 0, groups=c, bias=True)
        self.post_bn = nn.BatchNorm2d(c)
        self.act = nn.ReLU(inplace=True)
        nn.init.zeros_(self.dw1.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.post_bn(self.bn3(self.dw3(x)) + self.dw1(x) + x))

    @torch.no_grad()
    def to_fused_conv_bn_relu(self, dead_var_thr: float = 1e-8) -> ConvBNReLU:
        from torch.nn.utils.fusion import fuse_conv_bn_eval
        self.eval()
        c3 = fuse_conv_bn_eval(self.dw3, self.bn3)
        w = c3.weight.clone()
        b = c3.bias.clone()
        mid = self.k // 2
        w[:, :, mid : mid + 1, mid : mid + 1] += self.dw1.weight
        b += self.dw1.bias
        w[:, 0, mid, mid] += 1.0
        merged = nn.Conv2d(self.c, self.c, self.k, 1, mid, groups=self.c, bias=True).to(w.device, dtype=w.dtype).eval()
        merged.weight.copy_(w)
        merged.bias.copy_(b)
        dead = self.post_bn.running_var < dead_var_thr
        if dead.any():
            self.post_bn.weight.data[dead] = 0.0
        fused = fuse_conv_bn_eval(merged, self.post_bn)
        out = ConvBNReLU(self.c, self.c, k=self.k, s=1, p=mid, g=self.c)
        out.conv = fused
        out.bn = nn.Identity()
        return out


class QARepPW(nn.Module):
    """Quantization-Aware RepPointwise 1x1 Post-BN block:
      train:  ReLU(post_bn(bn1(pw1x1(x)) + x))
      deploy: algebraically folds into a single 1x1 PW Conv + ReLU (0 extra ops/Add on VIPNano-DI)."""
    def __init__(self, c: int):
        super().__init__()
        self.c = c
        self.pw1 = nn.Conv2d(c, c, 1, 1, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.post_bn = nn.BatchNorm2d(c)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.post_bn(self.bn1(self.pw1(x)) + x))

    @torch.no_grad()
    def to_fused_conv_bn_relu(self, dead_var_thr: float = 1e-8) -> ConvBNReLU:
        from torch.nn.utils.fusion import fuse_conv_bn_eval
        self.eval()
        c1 = fuse_conv_bn_eval(self.pw1, self.bn1)
        w = c1.weight.clone()
        b = c1.bias.clone()
        idx = torch.arange(self.c, device=w.device)
        w[idx, idx, 0, 0] += 1.0
        merged = nn.Conv2d(self.c, self.c, 1, 1, 0, bias=True).to(w.device, dtype=w.dtype).eval()
        merged.weight.copy_(w)
        merged.bias.copy_(b)
        dead = self.post_bn.running_var < dead_var_thr
        if dead.any():
            self.post_bn.weight.data[dead] = 0.0
        fused = fuse_conv_bn_eval(merged, self.post_bn)
        out = ConvBNReLU(self.c, self.c, k=1, s=1, p=0)
        out.conv = fused
        out.bn = nn.Identity()
        return out


class QARepDWPWBlock(nn.Module):
    """MobileOne/QARepVGG depthwise-separable block (0 Shuffle, 0 Add at deploy -> exact DSConv(c, c, k, s=1))."""
    def __init__(self, c: int, k: int = 3):
        super().__init__()
        self.c = c
        self.k = k
        self.dw = QARepDW(c, k=k)
        self.pw = QARepPW(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))

    @torch.no_grad()
    def to_fused_dsconv(self, dead_var_thr: float = 1e-8, with_id_bn: bool = False) -> DSConv:
        fdw = self.dw.to_fused_conv_bn_relu(dead_var_thr=dead_var_thr)
        fpw = self.pw.to_fused_conv_bn_relu(dead_var_thr=dead_var_thr)
        out = DSConv(self.c, self.c, k=self.k, s=1).to(device=fdw.conv.weight.device, dtype=fdw.conv.weight.dtype).eval()
        if with_id_bn:
            for dst, src in ((out.dw, fdw), (out.pw, fpw)):
                dst.conv.weight.data.copy_(src.conv.weight.data)
                dst.bn.weight.data.fill_(1.0)
                dst.bn.bias.data.copy_(src.conv.bias.data)
                dst.bn.running_mean.data.zero_()
                dst.bn.running_var.data.fill_(1.0 - float(dst.bn.eps))
        else:
            out.dw = fdw
            out.pw = fpw
        return out


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (3x serial 5x5 MaxPool, 100% VIPNano-DI 0x84 verified: +0.4% cycles, S1R2 ok=True)."""
    def __init__(self, c_in: int, c_out: int, mid: int = 36, k: int = 5):
        super().__init__()
        self.cv1 = ConvBNReLU(c_in, mid, k=1, p=0)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv2 = ConvBNReLU(mid * 4, c_out, k=1, p=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y0 = self.cv1(x)
        y1 = self.m(y0)
        y2 = self.m(y1)
        y3 = self.m(y2)
        return self.cv2(torch.cat([y0, y1, y2, y3], dim=1))


class DenseCSP(nn.Module):
    """Pure-dense VIP8000 Nano-D block: 1x1 split -> n x Conv3x3(h->h) | 1x1 shortcut -> zero-copy Cat -> 1x1 fuse.
    Zero ChannelShuffle, zero DWConv, zero MaxPool, zero Add (at deploy); qarep=True uses QARepBlock during training."""
    def __init__(self, c_in: int, c_out: int, n: int = 2, qarep: bool = False):
        super().__init__()
        h = c_out // 2
        self.a = ConvBNReLU(c_in, h, k=1, p=0)
        self.blocks = nn.Sequential(*[(QARepBlock(h) if qarep else ConvBNReLU(h, h, k=3)) for _ in range(n)])
        self.s = ConvBNReLU(c_in, h, k=1, p=0)
        self.o = ConvBNReLU(2 * h, c_out, k=1, p=0)

    def forward(self, x):
        return self.o(torch.cat([self.blocks(self.a(x)), self.s(x)], dim=1))


class YOLOXDecoupledHead(nn.Module):
    """Per-scale decoupled box + obj/cls head -> [B, 7, H*W]
    Order: [dx, dy, log(w/s), log(h/s), obj_logit, body_logit, head_logit]
    sigmoid_out (deploy only, see to_firmware): obj/body/head as probabilities, the firmware decoder does not apply sigmoid.
    """
    sigmoid_out = False
    def __init__(self, c_in: int, c_mid: int = 96, num_classes: int = 2, dense: bool = False):
        super().__init__()
        self.in_channels = c_in
        self.dense = dense
        if dense:
            self.reg_convs = nn.Sequential(ConvBNReLU(c_in, c_mid, k=3), ConvBNReLU(c_mid, c_mid, k=3))
            self.cls_convs = nn.Sequential(ConvBNReLU(c_in, c_mid, k=3), ConvBNReLU(c_mid, c_mid, k=3))
        else:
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
ARCH_PRESETS = {
    "stock": {"stem": 48, "widths": [96, 192, 384], "neck": "csp"},
    "c96": {"widths": [96, 232, 464]},
    "dense_vip": {
        "backbone": "dense", "stem": 48, "stem2": 48, "stem_pool": True,
        "widths": [96, 96, 144], "depths": [2, 3, 2],
        "neck": "dense_pan", "neck_c": 64, "fp": 48,
    },
    "dense_vip_qarep": {
        "backbone": "dense", "stem": 48, "stem2": 48, "stem_pool": True,
        "widths": [96, 96, 144], "depths": [2, 3, 2],
        "neck": "dense_pan", "neck_c": 64, "fp": 48, "qarep": True,
    },
    "dense_vip_sppf": {
        "backbone": "dense", "stem": 48, "stem2": 48, "stem_pool": True,
        "widths": [96, 96, 144], "depths": [2, 3, 2],
        "neck": "dense_pan", "neck_c": 64, "fp": 48, "sppf": True, "sppf_mid": 36,
    },
    "dense_vip_qarep_sppf": {
        "backbone": "dense", "stem": 48, "stem2": 48, "stem_pool": True,
        "widths": [96, 96, 144], "depths": [2, 3, 2],
        "neck": "dense_pan", "neck_c": 64, "fp": 48, "qarep": True, "sppf": True, "sppf_mid": 36,
    },
    "dense_vip_lite": {
        "backbone": "dense", "stem": 32, "stem2": 32,
        "widths": [64, 96, 128], "depths": [2, 3, 2],
        "neck": "dense_pan", "neck_c": 64, "fp": 48,
    },
    # V2.18 hardware-verified backbone upgrades (Acuity 5.21.1 + Mac 4-Gate + Dual-Poison 0 B at worst-case real entropy):
    "stock_s4deep_sppf": {
        "backbone": "shuffle", "stem": 48, "widths": [96, 192, 384], "depths": [4, 8, 5],
        "neck": "csp", "neck_c": 96, "fp": 64, "sppf": True, "sppf_mid": 32, "sppf_pos": "lat4",
    },
    # V1_noSPPF: exact stock_s4deep without lat4 SPPF (isolates s4=5 capacity gain from 16:9 SPPF seam spill; SH=3 like stock)
    "stock_s4deep": {
        "backbone": "shuffle", "stem": 48, "widths": [96, 192, 384], "depths": [4, 8, 5],
        "neck": "csp", "neck_c": 96, "fp": 64, "sppf": False,
    },
    "gelan_vip_full": {
        "backbone": "dense", "stem": 48, "stem_pool": True,
        "widths": [96, 144, 144], "depths": [2, 3, 2],
        "neck": "dense_pan", "neck_c": 64, "neck_n": 1, "fp": 64, "dense_head": False,
        "sppf": True, "sppf_mid": 36,
    },
    "gelan_vip_160": {
        "backbone": "dense", "stem": 48, "stem_pool": True,
        "widths": [96, 144, 160], "depths": [2, 2, 1],
        "neck": "dense_pan", "neck_c": 64, "neck_n": 1, "fp": 64, "dense_head": False,
        "sppf": True, "sppf_mid": 40,
    },
    "repvgg_plain_144": {
        "backbone": "repvgg", "stem": 48, "stem_pool": True,
        "widths": [96, 128, 144], "depths": [2, 2, 1],
        "neck": "dense_pan", "neck_c": 64, "neck_n": 1, "fp": 64, "dense_head": False,
        "qarep": True, "sppf": True, "sppf_mid": 36,
    },
    # R3_D3 (QARep-DWPW, 0 Shuffle / 0 Add at deploy): 1,394,816 B (+45.9 KiB), pool 629.7 KB, 4.723M cycles (-19.3% vs 0440)
    "qarep_dwpw_r3d3": {
        "backbone": "qarep_dwpw", "stem": 48, "stem_pool": True,
        "widths": [96, 192, 288], "depths": [3, 5, 3],
        "neck": "dense_pan", "neck_c": 64, "neck_n": 1, "fp": 64, "dense_head": False,
        "qarep": True, "sppf": True, "sppf_mid": 36, "sppf_pos": "c4",
    },
    # R4_CSP64 (QARep-DWPW [96,192,288] d=[3,6,3] + 64ch 5x5 DW CSP neck + lat4 SPPF(32)):
    # 4-Gate ALL PASS at max entropy: 1,334,592 B (+104.7 KiB), pool 629.7 KB (<677K official), 0 err, 0 B dual-poison
    "qarep_dwpw_r4_csp64": {
        "backbone": "qarep_dwpw", "stem": 48, "stem_pool": True,
        "widths": [96, 192, 288], "depths": [3, 6, 3],
        "neck": "csp", "neck_c": 64, "fp": 64, "dense_head": False,
        "qarep": True, "sppf": True, "sppf_mid": 32, "sppf_pos": "lat4",
    },
    # Training-only heterogeneous timm teachers (IN22K/1K pretrained, [B,1680,7] contract, never deployed to NPU):
    "timm_hgnetv2_b1": {
        "backbone": "timm", "timm_name": "hgnetv2_b1.ssld_stage2_ft_in1k",
        "timm_out_indices": [1, 2, 3],
        "neck": "csp", "neck_c": 192, "fp": 192, "dense_head": True,
        "sppf": True, "sppf_mid": 256, "sppf_pos": "c4",
    },
    "timm_repvgg_a0": {
        "backbone": "timm", "timm_name": "repvgg_a0.rvgg_in1k",
        "timm_out_indices": [2, 3, 4],
        "neck": "csp", "neck_c": 192, "fp": 192, "dense_head": True,
        "sppf": True, "sppf_mid": 256, "sppf_pos": "c4",
    },
}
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
                 neck: str = "pan", neck_c: int = 96, backbone: str = "shuffle", stem2: int = 48, stem_pool: bool = False,
                 qarep: bool = False, sppf: bool = False, sppf_mid: int = 36, sppf_pos: str = "c4",
                 neck_n: int = 2, dense_head: bool = None, timm_name: str = "", timm_out_indices=(1, 2, 3)):
        super().__init__()
        # ShuffleNetV2 1.0x: stem(24) -> s2(116, stride 8) -> s3(232, stride 16) -> s4(464, stride 32)
        # width != 1.0 (V2.5 teacher, e.g. 2.0x + fp=128 = 3.9M params): same strides / anchor grid / [B,1680,7] output.
        # V2.7 (resolve_arch): widths / depths / stem override, neck "csp" = the stock 2nd-slot neck + head stems.
        # V2.17 (dense_vip): backbone="dense" + neck="dense_pan" -> pure dense Conv3x3/1x1 + fused ReLU,
        # zero ChannelShuffle / zero DWConv; stem_pool=True uses MaxPool3x3 s=2 (Acuity 5.21.1 probed: 1.20 MB .nb,
        # 520 KB pool, 117 NN ops vs stock's 194 NN ops & 762 KB pool).
        # V2.18: sppf_pos="lat4" for stock_s4deep_sppf, neck_n/dense_head for gelan_vip_full, backbone="repvgg" for F3,
        # and backbone="timm" for training-only ImageNet-22K/1K heterogeneous teachers.
        # Defaults construct the same modules in the same order as before (same state_dict, same seeded init).
        c2, c3, c4 = widths or SHUFFLE_WIDTHS.get(width) or tuple(4 * max(1, int(round(c * width / 4))) for c in (116, 232, 464))
        d2, d3, d4 = depths or DEPTHS
        if neck not in ("pan", "csp", "dense_pan"):
            raise ValueError(f"neck {neck!r}")
        if backbone not in ("shuffle", "dense", "repvgg", "qarep_dwpw", "timm"):
            raise ValueError(f"backbone {backbone!r}")
        if sppf_pos not in ("c4", "lat4"):
            raise ValueError(f"sppf_pos {sppf_pos!r}")
        self.neck = neck
        self.backbone = backbone
        self.stem_pool = bool(stem_pool)
        self.use_qarep = bool(qarep)
        self.use_sppf = bool(sppf)
        self.sppf_pos = sppf_pos
        self.neck_n = int(neck_n)
        self.timm_name = timm_name
        self.timm_out_indices = tuple(int(i) for i in timm_out_indices)

        if backbone == "timm":
            import timm
            if not timm_name:
                raise ValueError("backbone='timm' requires timm_name")
            self.timm_backbone = timm.create_model(
                timm_name, pretrained=False, features_only=True, out_indices=self.timm_out_indices
            )
            c2, c3, c4 = [int(c) for c in self.timm_backbone.feature_info.channels()]
            cfg = getattr(self.timm_backbone, "default_cfg", None) or {}
            mean = cfg.get("mean", (0.485, 0.456, 0.406))
            std = cfg.get("std", (0.229, 0.224, 0.225))
            self.register_buffer("in_mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
            self.register_buffer("in_std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))
            if sppf and sppf_pos == "c4":
                self.sppf = SPPF(c4, c4, mid=int(sppf_mid), k=5)
        elif backbone == "dense":
            self.conv1 = ConvBNReLU(3, stem, k=3, s=2)               # 128x160
            if stem_pool:
                self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)  # 64x80 (48ch -> VIPNano-DI verified ok=True)
                s2_in = stem
            else:
                self.maxpool = ConvBNReLU(stem, stem2, k=3, s=2)     # 64x80
                s2_in = stem2
            self.stage2 = nn.Sequential(
                ConvBNReLU(s2_in, c2, k=3, s=2),                     # 32x40 (stride 8)
                DenseCSP(c2, c2, n=d2, qarep=qarep),
            )
            self.stage3 = nn.Sequential(
                ConvBNReLU(c2, c3, k=3, s=2),                        # 16x20 (stride 16)
                DenseCSP(c3, c3, n=d3, qarep=qarep),
            )
            self.stage4 = nn.Sequential(
                ConvBNReLU(c3, c4, k=3, s=2),                        # 8x10 (stride 32)
                DenseCSP(c4, c4, n=d4, qarep=qarep),
            )
            if sppf and sppf_pos == "c4":
                self.sppf = SPPF(c4, c4, mid=int(sppf_mid), k=5)
        elif backbone == "repvgg":
            self.conv1 = ConvBNReLU(3, stem, k=3, s=2)               # 128x160
            if stem_pool:
                self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)  # 64x80
                s2_in = stem
            else:
                self.maxpool = ConvBNReLU(stem, stem2, k=3, s=2)     # 64x80
                s2_in = stem2
            _blk = lambda ch: QARepBlock(ch) if qarep else ConvBNReLU(ch, ch, k=3)
            self.stage2 = nn.Sequential(ConvBNReLU(s2_in, c2, k=3, s=2), *[_blk(c2) for _ in range(d2)])
            self.stage3 = nn.Sequential(ConvBNReLU(c2, c3, k=3, s=2), *[_blk(c3) for _ in range(d3)])
            self.stage4 = nn.Sequential(ConvBNReLU(c3, c4, k=3, s=2), *[_blk(c4) for _ in range(d4)])
            if sppf and sppf_pos == "c4":
                self.sppf = SPPF(c4, c4, mid=int(sppf_mid), k=5)
        elif backbone == "qarep_dwpw":
            self.conv1 = ConvBNReLU(3, stem, k=3, s=2)               # 128x160
            if stem_pool:
                self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)  # 64x80
                s2_in = stem
            else:
                self.maxpool = ConvBNReLU(stem, stem2, k=3, s=2)     # 64x80
                s2_in = stem2
            _blk = lambda ch: QARepDWPWBlock(ch, k=3) if qarep else DSConv(ch, ch, k=3, s=1)
            # s2[0] uses dense 3x3 s=2 (avoids 1.23 MB POOL_DDR blowup on 64x80x48 DW); s3/s4 down use DSConv s=2
            self.stage2 = nn.Sequential(ConvBNReLU(s2_in, c2, k=3, s=2), *[_blk(c2) for _ in range(d2)])
            self.stage3 = nn.Sequential(DSConv(c2, c3, k=3, s=2), *[_blk(c3) for _ in range(d3)])
            self.stage4 = nn.Sequential(DSConv(c3, c4, k=3, s=2), *[_blk(c4) for _ in range(d4)])
            if sppf and sppf_pos == "c4":
                self.sppf = SPPF(c4, c4, mid=int(sppf_mid), k=5)
        else:
            self.conv1 = ConvBNReLU(3, stem, k=3, s=2)               # 128x160
            self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)      # 64x80

            self.stage2 = nn.Sequential(
                ShuffleUnit(stem, c2, 2, (32, 40)),                  # 32x40 (stride 8)
                *[ShuffleUnit(c2, c2, 1, (32, 40)) for _ in range(d2 - 1)],
            )
            self.stage3 = nn.Sequential(
                ShuffleUnit(c2, c3, 2, (16, 20)),                    # 16x20 (stride 16)
                *[ShuffleUnit(c3, c3, 1, (16, 20)) for _ in range(d3 - 1)],
            )
            self.stage4 = nn.Sequential(
                ShuffleUnit(c3, c4, 2, (8, 10)),                     # 8x10 (stride 32)
                *[ShuffleUnit(c4, c4, 1, (8, 10)) for _ in range(d4 - 1)],
            )
            if sppf and sppf_pos == "c4":
                self.sppf = SPPF(c4, c4, mid=int(sppf_mid), k=5)

        if neck == "dense_pan":
            self.lat2 = ConvBNReLU(c2, neck_c, k=1, p=0)
            self.lat3 = ConvBNReLU(c3, neck_c, k=1, p=0)
            self.lat4 = ConvBNReLU(c4, neck_c, k=1, p=0)
            if sppf and sppf_pos == "lat4":
                self.lat_sppf = SPPF(neck_c, neck_c, mid=int(sppf_mid), k=5)

            nn_pan = int(neck_n)
            self.td3 = DenseCSP(neck_c * 2, neck_c, n=nn_pan, qarep=qarep)
            self.td2 = DenseCSP(neck_c * 2, neck_c, n=nn_pan, qarep=qarep)
            self.bu3_down = ConvBNReLU(neck_c, neck_c, k=3, s=2)
            self.bu3 = DenseCSP(neck_c * 2, neck_c, n=nn_pan, qarep=qarep)
            self.bu4_down = ConvBNReLU(neck_c, neck_c, k=3, s=2)
            self.bu4 = DenseCSP(neck_c * 2, neck_c, n=1, qarep=qarep)

            dh = True if dense_head is None else bool(dense_head)
            self.head8 = YOLOXDecoupledHead(neck_c, fp, num_classes, dense=dh)
            self.head16 = YOLOXDecoupledHead(neck_c, fp, num_classes, dense=dh)
            self.head32 = YOLOXDecoupledHead(neck_c, fp, num_classes, dense=dh)
            return

        if neck == "csp":  # stock: laterals -> neck_c, CSP top-down (20x16, 40x32), 5x5-dw s2 + CSP bottom-up, 1x1 -> fp
            self.lat2, self.lat3, self.lat4 = (ConvBNReLU(c, neck_c, k=1, p=0) for c in (c2, c3, c4))
            if sppf and sppf_pos == "lat4":
                self.lat_sppf = SPPF(neck_c, neck_c, mid=int(sppf_mid), k=5)
            self.csp_td4, self.csp_td3, self.csp_bu4, self.csp_bu5 = (CSP(neck_c) for _ in range(4))
            self.down3, self.down4 = (nn.Sequential(ConvBNReLU(neck_c, neck_c, 5, 2, g=neck_c), ConvBNReLU(neck_c, neck_c, 1, p=0))
                                      for _ in range(2))
            self.hstem8, self.hstem16, self.hstem32 = (ConvBNReLU(neck_c, fp, k=1, p=0) for _ in range(3))
            dh = False if dense_head is None else bool(dense_head)
            self.head8, self.head16, self.head32 = (YOLOXDecoupledHead(fp, fp, num_classes, dense=dh) for _ in range(3))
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

    def load_timm_pretrained(self):
        """Load pretrained weights into self.timm_backbone (fresh training only; never called on eval/KD load)."""
        if self.backbone != "timm":
            return
        import timm
        src = timm.create_model(
            self.timm_name, pretrained=True, features_only=True, out_indices=self.timm_out_indices
        )
        self.timm_backbone.load_state_dict(src.state_dict())
        del src

    def backbone_modules(self) -> list:
        """Modules belonging strictly to the feature extractor (used by --freeze-backbone)."""
        if self.backbone == "timm":
            return [self.timm_backbone]
        return [self.conv1, self.maxpool, self.stage2, self.stage3, self.stage4]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.backbone == "timm":
            x_norm = (x - self.in_mean) / self.in_std
            c2, c3, c4 = self.timm_backbone(x_norm)
        else:
            x = self.maxpool(self.conv1(x))
            c2 = self.stage2(x)
            c3 = self.stage3(c2)
            c4 = self.stage4(c3)
        if getattr(self, "use_sppf", False) and getattr(self, "sppf_pos", "c4") == "c4":
            c4 = self.sppf(c4)
        if self.neck == "csp":
            return self._forward_csp(c2, c3, c4)

        p4 = self.lat4(c4)
        if getattr(self, "use_sppf", False) and getattr(self, "sppf_pos", "c4") == "lat4":
            p4 = self.lat_sppf(p4)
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
        if getattr(self, "use_sppf", False) and getattr(self, "sppf_pos", "c4") == "lat4":
            l4 = self.lat_sppf(l4)
        # concat order = the stock file's (its concat layers 93 / 101): upsampled tensor first, lateral second
        p4 = self.csp_td4(torch.cat([F.interpolate(l4, scale_factor=2, mode="nearest"), l3], dim=1))
        p3 = self.csp_td3(torch.cat([F.interpolate(p4, scale_factor=2, mode="nearest"), l2], dim=1))
        n4 = self.csp_bu4(torch.cat([self.down3(p3), p4], dim=1))
        n5 = self.csp_bu5(torch.cat([self.down4(n4), l4], dim=1))
        out = torch.cat([self.head8(self.hstem8(p3), 1280), self.head16(self.hstem16(n4), 320),
                         self.head32(self.hstem32(n5), 80)], dim=2)
        return out.permute(0, 2, 1).contiguous()


@torch.no_grad()
def to_firmware(model: "S5M2XShuffleYOLOX", grid_off: float, obj_shift: float,
                obj_alpha: float = 1.0, cls_shift=(0.0, 0.0)) -> "S5M2XShuffleYOLOX":
    """In place: make the [B,1680,7] output what the V2.7 decoder reads (docs/NPU-DECODE-CONTRACT.md).
    reg bias[0:2] += grid_off: training decodes (g + grid_off + dx) * s, firmware (g + dx) * s (legacy 0.5, V2.3 0).
    obj affine calibration (NPU-16): z_new = obj_alpha * z + obj_shift (default obj_alpha=1.0 -> pure shift).
    cls_shift: optional per-class (d_body, d_head) decoupled bias calibration.
    Sigmoid on obj/body/head inside the graph. All exact; same as fw_sim Firmware.export."""
    for h in (model.head8, model.head16, model.head32):
        h.reg_pred.bias[0:2] += grid_off
        if obj_alpha != 1.0:
            h.obj_pred.weight.mul_(float(obj_alpha))
            h.obj_pred.bias.mul_(float(obj_alpha))
        h.obj_pred.bias += obj_shift
        if cls_shift[0] != 0.0:
            h.cls_pred.bias[0] += float(cls_shift[0])
        if cls_shift[1] != 0.0:
            h.cls_pred.bias[1] += float(cls_shift[1])
        h.sigmoid_out = True
    return model.eval()


def compute_weight_outlier_reg(model: nn.Module, max_ratio: float = 10.0, dead_var_thr: float = 2e-3) -> torch.Tensor:
    """Differentiable BN-folded effective weight outlier regularizer (pure GPU tensor ops, zero .item() host syncs):
    penalizes layers whose fused per-tensor weight peak-to-mean ratio exceeds max_ratio plus L2 decay on dying BN channels."""
    dev = next(model.parameters()).device
    pen_sum = torch.zeros((), device=dev)
    viol_cnt = torch.zeros((), device=dev)
    dead_sum = torch.zeros((), device=dev)
    dead_cnt = torch.zeros((), device=dev)
    for mod in model.modules():
        if isinstance(mod, ConvBNReLU) and isinstance(mod.bn, nn.BatchNorm2d):
            bn = mod.bn
            inv_std = bn.weight / torch.sqrt(bn.running_var.detach() + bn.eps)
            w_eff = (mod.conv.weight * inv_std.view(-1, 1, 1, 1)).abs()
            ratio = w_eff.amax() / w_eff.mean().clamp(min=1e-6)
            excess = F.relu(ratio - float(max_ratio))
            is_viol = (ratio > float(max_ratio)).float()
            pen_sum = pen_sum + F.smooth_l1_loss(excess, torch.zeros_like(excess), reduction="sum")
            viol_cnt = viol_cnt + is_viol
            dead = (bn.running_var.detach() < float(dead_var_thr)).float()
            dead_sum = dead_sum + (bn.weight.square() * dead).sum()
            dead_cnt = dead_cnt + dead.sum()
    return pen_sum / viol_cnt.clamp(min=1.0) + 0.05 * (dead_sum / dead_cnt.clamp(min=1.0))


@torch.no_grad()
def fuse_qarep_for_qat(model: nn.Module, dead_var_thr: float = 1e-8) -> int:
    """Replace every QARepBlock in place with a single ConvBNReLU (conv bias=False, identity BatchNorm2d holding bias)
    before CLE / QAT observer attachment so fold_and_cle_into_identity_bn & attach_qat_u8 cover every 3x3 layer."""
    n_fused = 0
    was_train = model.training
    model.eval()
    for mod in model.modules():
        if isinstance(mod, nn.Sequential):
            for i in range(len(mod)):
                if isinstance(mod[i], QARepBlock):
                    fused = mod[i].to_fused_conv_bn_relu(dead_var_thr=dead_var_thr)
                    c = fused.conv.out_channels
                    dev, dt = fused.conv.weight.device, fused.conv.weight.dtype
                    rep = ConvBNReLU(c, c, k=3, s=1, p=1).to(device=dev, dtype=dt).eval()
                    rep.conv.weight.data.copy_(fused.conv.weight.data)
                    rep.bn.weight.data.fill_(1.0)
                    rep.bn.bias.data.copy_(fused.conv.bias.data)
                    rep.bn.running_mean.data.zero_()
                    rep.bn.running_var.data.fill_(1.0 - float(rep.bn.eps))
                    mod[i] = rep
                    n_fused += 1
                elif isinstance(mod[i], QARepDWPWBlock):
                    mod[i] = mod[i].to_fused_dsconv(dead_var_thr=dead_var_thr, with_id_bn=True)
                    n_fused += 1
    if n_fused > 0 and hasattr(model, "use_qarep"):
        model.use_qarep = False
    if was_train:
        model.train()
    return n_fused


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
        if isinstance(mod, nn.Sequential):
            for idx_b in range(len(mod)):
                if isinstance(mod[idx_b], QARepBlock):
                    mod[idx_b] = mod[idx_b].to_fused_conv_bn_relu(dead_var_thr=dead_var_thr)
                elif isinstance(mod[idx_b], QARepDWPWBlock):
                    mod[idx_b] = mod[idx_b].to_fused_dsconv(dead_var_thr=dead_var_thr, with_id_bn=False)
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
        elif isinstance(u, DenseCSP):
            if len(u.blocks):
                pairs.append((u.a.conv, [u.blocks[0].conv]))
                for i in range(len(u.blocks) - 1):
                    pairs.append((u.blocks[i].conv, [u.blocks[i + 1].conv]))
        elif isinstance(u, YOLOXDecoupledHead):
            if getattr(u, "dense", False):
                pairs += [(u.reg_convs[0].conv, [u.reg_convs[1].conv]), (u.cls_convs[0].conv, [u.cls_convs[1].conv]),
                          (u.reg_convs[1].conv, [u.reg_pred, u.obj_pred]), (u.cls_convs[1].conv, [u.cls_pred])]
            else:
                pairs += [(u.reg_convs[0].pw.conv, [u.reg_convs[1].dw.conv]), (u.cls_convs[0].pw.conv, [u.cls_convs[1].dw.conv]),
                          (u.reg_convs[1].pw.conv, [u.reg_pred, u.obj_pred]), (u.cls_convs[1].pw.conv, [u.cls_pred])]
        elif isinstance(u, CSP):
            pairs += [(u.a.conv, [u.b.conv]), (u.b.conv, [u.dw.conv]), (u.dw.conv, [u.d.conv])]
    def _head_first_conv(h, branch):
        c0 = getattr(h, branch)[0]
        return c0.conv if hasattr(c0, "conv") else c0.dw.conv

    if getattr(model, "neck", "pan") == "csp":
        pairs += [(d[0].conv, [d[1].conv]) for d in (model.down3, model.down4)]
        pairs += [(s.conv, [_head_first_conv(h, "reg_convs"), _head_first_conv(h, "cls_convs")])
                  for s, h in ((model.hstem8, model.head8), (model.hstem16, model.head16), (model.hstem32, model.head32))]
        if getattr(model, "use_sppf", False) and getattr(model, "sppf_pos", "c4") == "lat4" and hasattr(model, "lat_sppf"):
            pairs.append((model.lat4.conv, [model.lat_sppf.cv1.conv]))
    if getattr(model, "backbone", "shuffle") in ("dense", "repvgg", "qarep_dwpw"):
        # Complete full-width positively-homogeneous (ReLU/MaxPool) CLE pairs across dense/repvgg/qarep_dwpw backbone & PAN neck
        def _first_c(m):
            return m.conv if isinstance(m, ConvBNReLU) else m.dw.conv
        def _last_c(m):
            return m.conv if isinstance(m, ConvBNReLU) else m.pw.conv

        if isinstance(model.maxpool, ConvBNReLU):
            pairs += [(model.conv1.conv, [model.maxpool.conv]), (model.maxpool.conv, [_first_c(model.stage2[0])])]
        else:
            pairs.append((model.conv1.conv, [_first_c(model.stage2[0])]))
        if getattr(model, "backbone", "shuffle") == "dense":
            pairs += [
                (model.stage2[0].conv, [model.stage2[1].a.conv, model.stage2[1].s.conv]),
                (model.stage2[1].o.conv, [model.stage3[0].conv, model.lat2.conv]),
                (model.stage3[0].conv, [model.stage3[1].a.conv, model.stage3[1].s.conv]),
                (model.stage3[1].o.conv, [model.stage4[0].conv, model.lat3.conv]),
                (model.stage4[0].conv, [model.stage4[1].a.conv, model.stage4[1].s.conv]),
            ]
            s4_out_conv = model.stage4[1].o.conv
        else:  # repvgg or qarep_dwpw (QARepBlock / QARepDWPWBlock already folded into ConvBNReLU / DSConv by fold_bn)
            for st_mod in (model.stage2, model.stage3, model.stage4):
                for i in range(len(st_mod) - 1):
                    pairs.append((_last_c(st_mod[i]), [_first_c(st_mod[i + 1])]))
            pairs += [
                (_last_c(model.stage2[-1]), [_first_c(model.stage3[0]), model.lat2.conv]),
                (_last_c(model.stage3[-1]), [_first_c(model.stage4[0]), model.lat3.conv]),
            ]
            s4_out_conv = _last_c(model.stage4[-1])
        if getattr(model, "use_sppf", False) and getattr(model, "sppf_pos", "c4") == "c4":
            pairs += [(s4_out_conv, [model.sppf.cv1.conv]), (model.sppf.cv2.conv, [model.lat4.conv])]
        else:
            pairs.append((s4_out_conv, [model.lat4.conv]))
        if getattr(model, "neck", "") == "dense_pan":
            pairs += [
                (model.td2.o.conv, [model.bu3_down.conv, _head_first_conv(model.head8, "reg_convs"), _head_first_conv(model.head8, "cls_convs")]),
                (model.bu3.o.conv, [model.bu4_down.conv, _head_first_conv(model.head16, "reg_convs"), _head_first_conv(model.head16, "cls_convs")]),
                (model.bu4.o.conv, [_head_first_conv(model.head32, "reg_convs"), _head_first_conv(model.head32, "cls_convs")]),
            ]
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
    torch.onnx.export(m, torch.randn(1, 3, 256, 320), __import__("os").path.join(__import__("tempfile").gettempdir(), "v2_arch_check.onnx"),
                      input_names=["input"], output_names=["uid_1_out_0"],
                      opset_version=11, do_constant_folding=True, dynamo=False)
