# LUMIX DC-S5M2X 自研 AI 人像对焦模型（`hm_d_nw_2nd`）

> 适用机身：**Panasonic LUMIX DC-S5M2X (`MC8223X`, V2.7 `0x0274`)**  
> **一句话说明**：用 **NVIDIA RTX 5090** 从头训练并量化编译的人体 + 人头识别模型，直接替换相机原厂 `hm_d_nw_2nd` 槽位。重点解决原厂在**大光圈虚焦、夜景暗光、运动模糊、遮挡/侧脸**时经常框不住人的问题。  
> **当前状态**：已完成真机实刷并日常使用中（实机升至 `Ver. 3.0`，A 档 `1/2s` 暗光半按快门稳锁人头，`pool=762 KB` NPU 零报错）。  
> **特别鸣谢**：本项目的底层固件格式与刷写机制完全基于 **[doubleloves/lumix-s5m2x-research](https://github.com/doubleloves/lumix-s5m2x-research)**（**B站：醒目不醒目**）的开源逆向研究，详见文末[特别鸣谢](#五特别鸣谢与许可)。

---

## 一、效果怎么样？口径先说清楚

### 评测口径（严格透明，不玩文字游戏）
1. **怎么和原厂模型对比？**  
   S5M2X 原厂 `51_hm_d_nw_2nd` 的 NPU 二进制包在电脑仿真器里跑不起来。为了做严格同图对比，我们把官方 V2.7 固件里 `51_hm_d_nw_2nd` 的 122 层权重**拉回并转换成了等价 PyTorch 模型（FP32）**，再用反汇编还原出来的**相机真实解码规则**（2 路 NV12 输入、左上角对齐裁切、`score > 0.15`、按类 NMS `0.30`、每类最多输出 Top-10 框）跑统一测试。
2. **两套对比图的精确区别**：
   - **3,018 张主评测表 / 柱状图 1**：我方跑的是 **Acuity 真实整图 INT8 推理**（含完整量化精度损失），原厂是 **解包还原的 PyTorch FP32**（相当于让原厂占了“未算 INT8 掉点”的便宜，实机差距只会更大）。
   - **720 张场景 A/B（柱状图 2 + 16 组视觉对比图）**：原厂和我方均用 **PyTorch 权重 + 输出 UINT8 量化 + 固件解码** 在完全相同的误检率（`HardNeg FP = 0.03`）下逐图画框对比。
3. **训练环境**：全流程基于 **NVIDIA RTX 5090 (32 GB)** 完成深度分层光学虚焦 / 暗光 / 运动模糊增强与多阶段训练，再用 VeriSilicon Acuity 5.21.1 + TIM-VX v1.1.50 编译成相机原生 `0x00010014` `.nb` 模型。

### 3,018 张全量主评测：我方真实 INT8 vs 原厂（解包 PyTorch FP32）

| 模型 | 评测精度 | 无人图误检 (`FP/img`) | 人体找到率 (`FG-Body`) | 人头召回/精确 (`FG-Head`) | **重度虚焦 (`UFDD-Focus`)** | **运动模糊 (`UFDD-Motion`)** | 暗光 (`UFDD-Dark`) | **极暗夜景 (`DarkFace`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 原厂 `51_hm_d_nw_2nd`（低误检档） | 解包 PyTorch FP32 | 0.028 | 0.218 | 0.431 / 0.80 | 0.296 / 0.67 | 0.257 / 0.54 | 0.269 / 0.45 | 0.097 / 0.41 |
| **#1 旗舰 `v214_stock_fp003`（真机在用）** | **真实 Acuity INT8** | **0.021** | **0.341** | **0.579 / 0.81** | **0.557 / 0.57** | **0.478 / 0.50** | **0.346 / 0.42** | **0.578 / 0.23** |
| 原厂 `51_hm_d_nw_2nd`（高敏档） | 解包 PyTorch FP32 | 0.098 | 0.256 | 0.469 / 0.74 | 0.336 / 0.63 | 0.320 / 0.51 | 0.303 / 0.42 | 0.124 / 0.36 |
| **#2 高灵敏度 `v214_stock_cal`** | **真实 Acuity INT8** | 0.108 | **0.398** | **0.615 / 0.68** | **0.602 / 0.49** | **0.492 / 0.40** | **0.407 / 0.35** | **0.628 / 0.13** |
| **#3 小内存备选 `v213_c96_cal`** | **真实 Acuity INT8** | 0.070 | 0.370 | 0.565 / 0.76 | 0.593 / 0.55 | 0.472 / 0.47 | 0.365 / 0.40 | 0.488 / 0.18 |

> 讲人话看结果（以日常主力 **#1 旗舰** 为例，误检比原厂更低 `0.021 vs 0.028`）：  
> - **日常人头检出**：`43.1% → 57.9%`（提升 **+14.8%**）  
> - **大光圈重度虚焦**：`29.6% → 55.7%`（接近 **翻倍**）  
> - **运动模糊**：`25.7% → 47.8%`（提升 **+22.1%**）  
> - **极暗夜景**：`9.7% → 57.8%`（提升近 **6 倍**）

### 实测对比图一览

#### 1. 3,018 张主评测柱状图（我方真实 Acuity INT8 vs 原厂解包 PyTorch FP32）
![3018图真实INT8对比原厂2nd](images/benchmark_int8_vs_stock.svg)

#### 2. 720 张离线场景 A/B 命中率（均走 PyTorch 导出 + 固件解码口径）
![CAMTEST 720图离线A/B对比](images/camtest_ab_summary.svg)

#### 3. 16 组典型场景同阈值（`@FP 0.03`）逐图对比（左：原厂 2nd 解包 PyTorch ｜ 右：自研 V2.14）
> 从上到下共 4 组：**日常人像/遮挡 (`portrait`)**、**重度虚焦 (`defocus`，原厂 4 组全漏，V2.14 全部稳框)**、**极暗夜景 (`dark`，原厂全漏，V2.14 稳定起框)**、**无人负样本 (`neg`，原厂把狗误判成了人，V2.14 零误检)**。

![原厂2nd与自研V2.14十六场景视觉对比](images/compare_stock_vs_v214.jpg)

---

## 二、提供哪 3 个可刷写 `.nb` 模型？（Releases 下载）

前往本仓库 **[Releases](https://github.com/1RHorizon/lumix-s5m2x-ai-af/releases)** 下载对应 `.nb`（纯自训模型权重，不含任何松下官方固件代码）：

| 版本 | 文件名 | 文件大小 / NPU 内存池 (`pool`) | 适合谁？ |
|---|---|---|---|
| **#1 旗舰主力（首选）** | `v214_stock_fwqat_ma_fp003_nofold_timvx_0x10014.nb` | `1,299,520 B` / `762,880 B` | **95% 的人直接刷这个**：误检极低（空景基本不乱飘框），暗光/虚焦大幅碾压原厂，**本人真机 `Ver. 3.0` 正在用** |
| **#2 高灵敏度版** | `v214_stock_fwqat_ma_cal_nofold_timvx_0x10014.nb` | `1,299,520 B` / `762,880 B` | 常拍极暗夜市/舞台/远景小人、想要最高起框率的人（复杂背景偶尔误检略多于 #1） |
| **#3 小内存兜底版** | `v213_c96_fwqat_ma_cal_timvx_0x10014.nb` | `1,344,384 B` / `615,808 B` | 内存池严格小于原厂 2nd（`677,376 B`），偏保守用户的备选 |

所有 `.nb` 均已过 `tools/verify_vpmn.py` 全部 16 段格式与算子校验（`version=0x00010014`, `hw_target=0x84`, `feat_db=0x23`, `SH=3`, `empty_ops=0`）。

---

## 三、怎么刷进自己的 S5M2X？（V2.7）

> ⚠️ **先讲明白**：仓库**不提供**松下官方固件、现成 `.upd` 刷机包或 AES 密钥。你需要用**自己从松下官网下的 `S5m2XV27.bin`**、**自己相机导出的 `S5M2XF.TXT`** 和 **自己提取的机身 AES 密钥**，在本地用 [tools/pack_full_upd.py](tools/pack_full_upd.py) 花几秒钟打包生成专属刷机文件。  
> **上机前请务必完整看完防踩坑教程 → [docs/FLASHING-GUIDE.md](docs/FLASHING-GUIDE.md)**。

### 核心流程 5 步走

1. **装唯一依赖（仅需 `numpy`）**：
   ```bash
   pip install -r requirements.txt
   ```
2. **验一下下载的 `.nb` 没下坏**：
   ```bash
   python tools/verify_vpmn.py <model>_timvx_0x10014.nb
   ```
3. **备份 EEPROM 五区 + 开 `policy = 1`**（只在第一次需要进服务模式）：
   - 拔 USB → 关机 → 按住 `PLAY + AF-ON` 开机进服务模式 → `ROM BACKUP → DSC→SD` 导出 5 个 `.TXT` 异地存两份；
   - 按 [FLASHING-GUIDE.md](docs/FLASHING-GUIDE.md) 把 `S5M2XF.TXT` 的 `Hc00` 行第 14 个数从 `0000` 改为 `0001` 写回相机。
4. **本地打包**（脚本白名单锁死只改 `eep_fix` + 单槽 `hm_d_nw_2nd`，其余 56 个官方组件原封不动直通，并自动做 7 项安全核对）：
   ```bash
   export LUMIX_AES_KEY="<你自行提取的32位hex密钥>"

   # (1) 先打无害探针包（不换模型，先验证菜单升级流程，对应 S5M2XV28.BIN）
   python tools/pack_full_upd.py build \
     --pkg work/S5m2XV27.bin \
     --eep-fix-txt work/S5M2XF.TXT \
     --policy 1 --version 0x0280 \
     --out work/S5M2X_full_0280_probe.upd

   # (2) 打旗舰 AI 模型包（对应 S5M2XV30.BIN）
   python tools/pack_full_upd.py build \
     --pkg work/S5m2XV27.bin \
     --eep-fix-txt work/S5M2XF.TXT \
     --policy 1 --version 0x0300 \
     --slot hm_d_nw_2nd \
     --nb work/v214_stock_fwqat_ma_fp003_nofold_timvx_0x10014.nb \
     --allow-over-pool \
     --out work/S5M2X_full_0300_v214_fp003.upd

   # (3) 顺手打个原厂回滚包留底（对应 S5M2XV39.BIN）
   python tools/pack_full_upd.py build \
     --pkg work/S5m2XV27.bin \
     --eep-fix-txt work/S5M2XF.TXT \
     --policy 1 --version 0x0390 \
     --out work/S5M2X_full_0390_rollback_stock.upd
   ```
5. **机内格式化卡槽 1 → 菜单升级**（最容易踩的坑！）：
   - **一定要先用相机自己的 `MENU → 设置 → 卡格式化 → 卡槽 1` 格式化 SD 卡**（否则极易直接弹“未找到固件更新文件”）；
   - 先拷 `S5M2XV28.BIN` 到根目录（核对大小精确 `179,207,168 B` 并安全弹出），满电拔 USB 进 **`MENU → 设置 → 版本显示 → 固件更新`** 升到 `Ver. 2.8`；
   - 删掉 `S5M2XV28.BIN`，拷入 `S5M2XV30.BIN` 再走一次菜单升级（不用再进服务模式），重启看到 `Ver. 3.0` 就搞定了！

---

## 四、仓库结构

```text
lumix-s5m2x-ai-af/
├── LICENSE                         # 代码 MIT / 模型权重与文档 CC BY-NC 4.0
├── README.md                       # 项目总览、对比图与刷机速览
├── requirements.txt                # 打包脚本最小依赖（numpy）
├── tools/                          # 开箱即用的刷机打包与校验工具
│   ├── pack_full_upd.py            # 主力：58 组件白名单全量 UPD 打包与 7 项安全审计
│   ├── verify_vpmn.py              # VPMN/NBG 容器与算子校验
│   ├── decrypt_upd.py              # 官方 UPD 解密与校验
│   ├── pack_partial_upd.py         # 共用校验库
│   ├── lumix_aes5.py               # 5 轮 AES-128-CBC（MIT，源自 doubleloves/lumix-s5m2x-research）
│   └── upd_format.py               # LUMIX UPD v3 容器解析/重建（MIT，源自 doubleloves/lumix-s5m2x-research）
├── ai_model/                       # 完整模型代码、增强、RTX 5090 训练脚本、仿真评测与 NBG 编译链
│   ├── models/model_v2.py          # 网络结构 + 固件导出折叠 / CLE
│   ├── datasets/camera_aug.py      # 深度分层光学虚焦 / 暗光 / V-Log / NV12 增强
│   ├── datasets/LICENSES.md        # 数据集与教师模型许可说明
│   ├── train/train_v2.py           # 主训练脚本（--fw-contract、EMA、QAT）
│   ├── train/qat_fake.py           # 伪量化 QAT 模块
│   ├── audit/fw_sim.py             # 固件解码口径离线仿真器
│   ├── audit/eval_sweep.py         # 多档误检率召回评测脚本
│   └── compiler/                   # ONNX 导出、TIM-VX 0x00010014 NV12 桥接与编译脚本
├── docs/
│   ├── FLASHING-GUIDE.md           # 详细刷机、回滚与常见报错排查手册
│   ├── BENCHMARKS.md               # 3,018 图真实 INT8 & 720 图 A/B 完整数据说明
│   └── NPU-DECODE-CONTRACT.md      # S5M2X V2.7 NPU 解码契约反汇编实证
└── images/                         # 评测对比图与 16 场景视觉 A/B 图
    ├── benchmark_int8_vs_stock.svg
    ├── camtest_ab_summary.svg
    └── compare_stock_vs_v214.jpg
```

---

## 五、特别鸣谢与许可

### 特别鸣谢（Special Thanks）

衷心感谢 **[doubleloves/lumix-s5m2x-research](https://github.com/doubleloves/lumix-s5m2x-research)** 的原作者（**B站：[醒目不醒目](https://search.bilibili.com/upuser?keyword=%E9%86%92%E7%9B%AE%E4%B8%8D%E9%86%92%E7%9B%AE)**）！

本项目能够把自训 AI 模型真正刷进 S5M2X 机身运行，完全站在原作者无私开源的底层逆向研究肩膀上，包括但不限于：
- LUMIX UPD v3 固件容器解析与重建工具（[upd_format.py](tools/upd_format.py)，MIT）；
- 5 轮 AES-128-CBC 加解密实现与取钥方案（[lumix_aes5.py](tools/lumix_aes5.py)，MIT）；
- `eep_fix+0x1801A`（`policy=1`）跳过外层 ECDSA 验签机制、变砖风险分级与 VPMN 容器逆向分析。

没有原作者的开拓性工作，就没有本项目。强烈建议大家去关注并 Star 原作者仓库：https://github.com/doubleloves/lumix-s5m2x-research ！

### 许可协议与免责声明

- **许可协议**：详见 [LICENSE](LICENSE)——**代码 MIT**，**模型权重（`.nb`/`.pt`）与文档 CC BY-NC 4.0（仅供个人非商业学习与自用研究，禁止任何商业售卖）**。
- **免责声明**：本仓库不包含任何松下官方固件二进制、密钥或私密备份。刷写相机存在不可逆风险，请严格按 [docs/FLASHING-GUIDE.md](docs/FLASHING-GUIDE.md) 做好 EEPROM 双备份并在满电状态下操作，一切风险由使用者自行承担。
