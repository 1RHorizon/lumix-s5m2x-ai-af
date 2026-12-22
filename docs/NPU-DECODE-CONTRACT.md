# S5M2X V2.7 VIP-NPU 解码契约与 RAM-only 接口实证（`◆`）

> 核验日期：2026-12-10｜对象：**Panasonic LUMIX DC-S5M2X (MC8223X) V2.7 (`0x0274`)**
> 证据来源：官方 `S5m2XV27.bin`（`58/58` SHA-256 验证通过）解密后的：
> - `compress_pr_app.bin`（`36,160,000 B`，SHA-256 `75a4946f2b762f0bee32fcd501fcdac0ff7e00f4ba31ab46fa84e2b69eb3b333`，加载基址 `VA = file_off + 0x11CA36000`）
> - `50_hm_d_nw_1st.bin` .. `56_hm_d_nw_7th.bin`（7 槽 VPMN NBG）
> - `34_hm_c_ddr.bin` / `35_hm_d_ddr.bin`（CEVA-XM4 CDNN）
>
> 合规声明：本文档**不含**固件二进制、AES 密钥、相机序列号或私密备份。

---

## 1. 一页结论（彻底替代此前所有 `◇` 猜测）

> **架构纠偏**：VIP Lite NPU（`hm_d_nw_1st..7th`）的 `[7, 1680, 1]` 输出解码与 NMS **不在 CEVA DSP**，而在 **`compress_pr_app.bin` 的 ARM64 模块 `iefw_ian_object.c`（`0x1044D00–0x104651F`）** 中执行。`35_hm_d_ddr.bin` 是旧 CEVA-XM4 CDNN 的 SSD 检测引擎（`hudet/src/detect.c`、`PriorBoxLayer`、`XM4DetectionOutputKernel`），与 VIP Lite 的 `[7, 1680, 1]` 无关。

| 契约项 | S5M2X V2.7 实锤值（`◆`） | 证据地址（`compress_pr_app.bin` file off） | 对自研模型的直接影响 |
|---|---|---|---|
| **Sigmoid 位置** | **必须在 NPU 模型内部！** 固件解码器**不做 `sigmoid()`** | `0x1045DD4–0x1045E4C` + 原厂 `51_hm_d_nw_2nd.bin` `layer[137,143,158,165]` | **致命纠偏**：训练用 `BCEWithLogitsLoss`，导出 ONNX 时必须对 `ch[4:7]` 接 `Sigmoid`，否则负 logit 相乘会全屏爆假框 |
| **网格中心公式** | **`cx = (gx + dx) * stride`，`cy = (gy + dy) * stride`（无 `+0.5`！）** | `0x1045E54–0x1045EEC` | **致命纠偏**：`build_anchors` 必须去掉 `+0.5`（否则整体偏移 4/8/16 px） |
| **宽高公式** | `bw = expf(ch2) * stride`，`bh = expf(ch3) * stride` | `0x1045E98–0x1045ED0` | 与 YOLOX 一致 |
| **输出内存布局** | `stride = 8 (40×32) → 16 (20×16) → 32 (10×8)`，行优先（`gy` 外 `gx` 内），每锚点 `num_classes + 5 = 7` B 连续 | `0x1045D64–0x1045F5C` | 与 `[7, 1680, 1]`（ONNX `[1, 1680, 7]`）一致 |
| **输出 `scale / zp`** | **运行时动态读取 NBG 头**（`vip_query_output` `prop=5/6`），不写死 `0.022709/125` | `0x104638C–0x10463E8` (`bl 0xBA7DA0`) | 无需强锁固定小数；`ch[4:7]` 过 Sigmoid 后自然在 `[0,1]`，只需将 `ch[0:4]` 约束在约 `[-2.8,+2.8]` 吃满 256 级精度 |
| **置信度公式与阈值** | `if (raw[4] == zp) skip; score = obj * cls_c > 0.15f`，单格跨类 `argmax` | `0x1045DDC–0x1045E4C`，`0.15f @ 0x1046518` | 评测操作点对齐 `score_thr = 0.15` |
| **NMS 算法与阈值** | 按输出类别独立贪心 NMS，**`IoU > 0.30f`**，整数闭区间面积 `(x2-x1+1)*(y2-y1+1)` | `0x1044DE0–0x1044EA8`，`0.30f @ 0x104651C` | 评测对齐 `iou_thr = 0.30` |
| **每类结果上限** | **Top-10 / 类**（2nd 槽最多 `2 × 10 = 20` 框） | `0x104613C` / `0x10464D0` (`mov w26, #0xa`) | 无需特殊处理 |
| **2nd 槽类别语义** | `cls 0 → 0 (人体 body)`，`cls 1 → 3 (人头 head)`，独立 NMS | `0x1046284`、`0x1044D00`、`0x700954–0x700978` | 与 V2/V2.1 训练集 `0=body, 1=head` 一致 |
| **Letterbox 对齐与画幅** | **严格左上角对齐 `(0, 0)`，黑边仅在底部！** 裁剪 `[0, W-1] × [0, H-1]`：`3:2→320×212`、`16:9→320×180`、`4:3→320×240`、`宽幅→320×106` | `0x1045580–0x1045664`、`0x1045BF0–0x1045C34` | 否定 `474`“上下各 22 行居中”猜测；与 GH7 一致，训练应以 `topleft` 为主，评测改为 `topleft` |
| **RAM-only 指针表** | 7 槽 NPU 模型 DRAM 指针表基址 **`0x116CC2270`**（8 B/槽，每槽 `0x160000` B）；**2nd 槽 = `*(uint64_t*)0x116CC2278`** | `0x702660–0x7026A4` (`human_detect_middle_nand.c`) | 服务模式零写 Flash 替换入口 |

---

## 2. ARM64 解码器逐段伪代码还原（`compress_pr_app.bin`）

### 2.1 入口与参数查询（`0x1046260–0x10464E4`）
```c
// 0x104638C..0x10463E8: 通过 vip_query_output (0xBA7DA0) 动态读取输出张量属性
vip_query_output(net, 0, VIP_BUFFER_PROP_DIM_SIZE /*2*/, dims);
ctx->num_anchors  = dims[1];      // [x19+0x3a0] = 1680
ctx->num_channels = dims[0];      // [x19+0x3a4] = 7 (2nd)
ctx->num_classes  = dims[0] - 5;  // [x19+0x3a8] = 2
vip_query_output(net, 0, VIP_BUFFER_PROP_TF_SCALE      /*5*/, &ctx->scale); // [x19+0x340]
vip_query_output(net, 0, VIP_BUFFER_PROP_TF_ZERO_POINT /*6*/, &ctx->zp);    // [x19+0x344]

// 0x104644C..0x10464D8: Decode -> NMS -> Per-Class Top-10
decode_yolox(ctx, raw_buf, &cand_end, cls_map, 0.15f /*@0x1046518*/);       // bl 0x1045C90
nms_per_group(nms_buf, &nms_end, raw_buf, cand_end, n_grp, 0.30f /*@0x104651C*/); // bl 0x1044EB0
sort_top10_per_class(nms_buf, nms_end, tmp, out_result, n_cls);             // bl 0x1045FA0 (k=10)
```

### 2.2 逐锚点解码循环（`0x1045D64–0x1045F60`）
```c
int stride = 8;                      // w24 = 8; 每大轮 stride += stride -> 8, 16, 32
int stride_stride_bytes = num_classes + 5; // x19 = 7
for (int level = 0; level < 3; level++, stride *= 2) {
    int gw = ctx->in_w / stride;     // 40, 20, 10
    int gh = ctx->in_h / stride;     // 32, 16,  8
    for (int gy = 0; gy < gh; gy++) {
        for (int gx = 0; gx < gw; gx++, ptr += stride_stride_bytes) {
            uint8_t raw_obj = ptr[4];
            if (raw_obj == ctx->zp) continue;                     // 0x1045DDC
            float obj = (int)(raw_obj - ctx->zp) * ctx->scale;    // 0x1045DEC (无 sigmoid)

            int best_c = -1;
            float best_score = -1.0f;
            for (int c = 0; c < ctx->num_classes; c++) {
                float cls = (int)(ptr[5 + c] - ctx->zp) * ctx->scale; // 0x1045E28 (无 sigmoid)
                float score = cls * obj;                              // 0x1045E2C
                if (score > score_thr /*0.15f*/ && score > best_score) {
                    best_score = score;
                    best_c = c;
                }
            }
            if (best_c < 0) continue;

            // 0x1045E78..0x1045EEC: 无 +0.5 网格偏移
            float cx = ((float)gx + (int)(ptr[0] - ctx->zp) * ctx->scale) * (float)stride;
            float cy = ((float)gy + (int)(ptr[1] - ctx->zp) * ctx->scale) * (float)stride;
            float bw = expf((int)(ptr[2] - ctx->zp) * ctx->scale) * (float)stride; // bl 0xE9170
            float bh = expf((int)(ptr[3] - ctx->zp) * ctx->scale) * (float)stride;

            int x1 = (int)(cx - 0.5f * bw);
            int y1 = (int)(cy - 0.5f * bh);
            int x2 = (int)(cx + 0.5f * bw);
            int y2 = (int)(cy + 0.5f * bh);
            // 0x1045BB0..0x1045C7C: clamp 到 [0, clip_w-1] x [0, clip_h-1]，无 top padding 减法
        }
    }
}
```

### 2.3 画幅与 Letterbox 裁剪尺寸表（`0x1045580–0x1045664`）
| 模式 ID (`[x7+4]`) | `clip_w` (`w4`) | `clip_h` (`w3`) | 对应画幅 | 黑边区域（在 `320×256` 画布内） |
|---:|---:|---:|---|---|
| `2` | `320` (`0x140`) | `212` (`0xD4`) | 3:2 全画幅拍照 | `y ∈ [212, 256)`（底部 44 行） |
| `9` | `320` (`0x140`) | `180` (`0xB4`) | 16:9 视频 | `y ∈ [180, 256)`（底部 76 行） |
| `3` | `320` (`0x140`) | `240` (`0xF0`) | 4:3 | `y ∈ [240, 256)`（底部 16 行） |
| `1` | `320` (`0x140`) | `106` (`0x6A`) | 宽幅（~3:1） | `y ∈ [106, 256)`（底部 150 行） |

---

## 3. 原厂 7 槽 NPU 模型实解基线（`50..56_hm_d_nw_*.bin`）

全部 7 槽均为 `VPMN v0x00010014` / `hw_target=0x84` / `feat_db=0x23` / `vip_sram=131,072` / 2 路 NV12 输入（`[320,256,1,1]` + `[320,128,1,1]`，`layer[0]=pre_process_nv12_copy_U8toU8`），定长槽 `0x160000`（`1,441,792 B`）：

| 槽位 | 文件 | 模型名 | 对应主体 | `layers` / `ops` | `pool.size` | 输出 dims | 输出 `scale` / `zp` | 约反量化范围 |
|---|---|---|---|---|---:|---|---|---|
| 0 (1st) | `50_hm_d_nw_1st` | `nanodetanimal4class_uint8_NCHW` | 动物（Animal，4 类） | 169 / 510 | 677,376 | `[9, 1680, 1]` | `0.018304` / `80` | `[-1.46, +3.20]` |
| **1 (2nd)** | **`51_hm_d_nw_2nd`** | **`nanodethuman2classprecision_uint8_NCHW`** | **人物（Human，2 类）** | **169 / 501** | **677,376** | **`[7, 1680, 1]`** | **`0.022709` / `125`** | **`[-2.84, +2.95]`** |
| 2 (3rd) | `52_hm_d_nw_3rd` | `nanodetABeye_uint8_NCHW` | 动物眼 + 鸟眼（Animal/Bird Eye，2 类，解包实测：`c0=动物眼 / c1=鸟眼`） | 169 / 501 | 677,376 | `[7, 1680, 1]` | `0.025247` / `63` | `[-1.59, +4.85]` |
| 3 (4th) | `53_hm_d_nw_4th` | `nanodettrain_uint8_NCHW` | 汽车（Car，3 类） | 168 / 489 | 815,488 | `[8, 1680, 1]` | `0.021938` / `73` | `[-1.60, +3.99]` |
| 4 (5th) | `54_hm_d_nw_5th` | `nanodettrain_uint8_NCHW` | 摩托车（Motorcycle，2 类） | 169 / 501 | 677,376 | `[7, 1680, 1]` | `0.018018` / `79` | `[-1.42, +3.17]` |
| 5 (6th) | `55_hm_d_nw_6th` | `nanodettrain_uint8_NCHW` | 火车（Train，2 类） | 169 / 501 | 677,376 | `[7, 1680, 1]` | `0.018290` / `88` | `[-1.61, +3.05]` |
| 6 (7th) | `56_hm_d_nw_7th` | `nanodettrain_uint8_NCHW` | 飞机（Airplane，2 类） | 169 / 501 | 677,376 | `[7, 1680, 1]` | `0.021368` / `74` | `[-1.58, +3.87]` |

> 注：`51_hm_d_nw_2nd` 末尾层 `137 / 143 / 158 / 165` 为 `ActivationLayer`（Sigmoid），`166` 为 `ConcatLayer`，`167` 为 `TensorTranspose`，与 ARM64 解码器“无 sigmoid”完全互证。

---

## 4. 对已有权重（V2.1 / V2.2）与后续训练（V2.3）的精确适配方案

### 4.1 已有权重（V2.1 / V2.2a / V2.2b）无需作废 — 导出期零重训精确对齐
1. **网格 `+0.5` 偏移零重训消除**：训练解码为 `(gx + 0.5 + dx_train) * stride`，固件解码为 `(gx + dx_fw) * stride`。导出前直接对每个尺度 `reg` 末层卷积偏置加 **`+0.5`**（`reg_conv.bias[0] += 0.5; reg_conv.bias[1] += 0.5`），即可使 `dx_fw = dx_train + 0.5`，与训练坐标数学逐位等价。
2. **模型内部补 `Sigmoid`**：导出 ONNX 包装层对 `out[:, :, 4:]` 套 `torch.sigmoid()`，使导出的 `.nb` 直接输出概率 `[0, 1]`，并同步复核 `.nb` 体积与 `pool.size`（预计仍远低于 `1,441,792 B` / `677,376 B`）。
3. **对齐固件硬编码阈值 `0.15f`（关键！）**：V2.1 因对 `obj/cls` 加了 `±2.8` hinge 且 prior bias 改为 `-2.8`，`HardNeg FP/img=0.10` 的工作阈值飘到了 `≈ 0.855`；若直接导出上机，`score > 0.15f` 会引发大量误检！导出前须通过离线标定**平移 `obj` 末层卷积 bias**（减小 `obj_conv.bias`，不增任何算子），把 `FP/img = 0.10` 对应的工作点压回 `0.15f` 附近，并在 `eval_sweep.py` 按 `score_thr=0.15, iou_thr=0.30` 实测验收。

### 4.2 后续训练（V2.3）彻底消除历史包袱
1. **`build_anchors()` 去掉 `+ 0.5`** → `ax, ay = gx * st, gy * st`；
2. **`rng` 越界惩罚只约束回归 4 通道 `preds[:, :, :4]` 到 `[-2.8, +2.8]`**（`ch[4:7]` 导出时经 Sigmoid 自动收束在 `[0, 1]`，彻底解决 V2.1 `§3.7` 中“分数最高被卡在 0.89、工作阈值 0.86 余量极小”的量化瓶颈！），同时恢复标准 YOLOX prior bias `-4.6`；
3. **Letterbox 对齐**：评测集（`is_train=False`）改 **`align_mode="topleft"`**，训练集将 `topleft` 占比提至 **85%–90%**（保留 10%–15% 轻微抖动）；
4. **评测口径**：在现有 `thr_at_fp(0.10)` 之外，同步记录固件真实固定门限 **`score_thr=0.15, nms_iou=0.30`** 下的召回与 `HardNeg FP/img`。
