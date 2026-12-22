# LUMIX DC-S5M2X 自定义 AI 人像识别模型（`hm_d_nw_2nd`）

> 面向 **Panasonic LUMIX DC-S5M2X (`MC8223X`, V2.7 `0x0274`)** 的自研重训 VIP-NPU 人像（人体 + 人头）检测模型、全量 Acuity INT8 评测数据与安全刷写打包工具链。  
> **状态：已完成真机端到端实刷与实拍验证（实机 `Ver. 3.0` 运行中，A 档 1/2s 暗光半按稳锁人头，`pool=762 KB` NPU 零报错）。**  
> **特别鸣谢**：本项目基于 **[doubleloves/lumix-s5m2x-research](https://github.com/doubleloves/lumix-s5m2x-research)**（**B站：醒目不醒目**）的开源逆向研究成果，详见文末[特别鸣谢](#五特别鸣谢与许可)。

---

## 一、这个项目解决了什么？

S5M2X 的主体识别由机身内嵌的 VeriSilicon VIP Lite NPU 运行 7 个独立 VPMN 模型槽（`hm_d_nw_1st`..`7th`）。其中 **`51_hm_d_nw_2nd`** 负责核心的人体（`body`）与人头（`head`）检测，也是全机**不在启动链上、风险最低**的替换目标。

原厂 `hm_d_nw_2nd` 在**大光圈重度虚焦（Bokeh）、暗光/极暗光、运动模糊、遮挡与侧脸**下检出率明显偏弱。本项目严格按逆向实锤的 **S5M2X V2.7 NPU 解码契约**（2 路 NV12 输入 `[320,256]` + `[320,128]`、左上角 Letterbox、内部 Sigmoid、输出 `[7,1680,1]` UINT8、`0x00010014 / hw_target=0x84 / feat_db=0x23`），从头训练并量化编译了全新的兼容 `.nb` 模型。

### 3,018 张全量评测：真实 Acuity INT8 对比原厂 2nd

所有数据均按固件逐指令还原的解码路径（`score > 0.15f`、按类 NMS `IoU > 0.30`、每类 Top-10、左上对齐 NV12）在 **3,018 张**评测集上同口径实测（详见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)）：

| 模型 | 量化精度 | HardNeg 误检 (`FP/img`) | FG-Body (找到率) | FG-Head (`R / P`) | **UFDD-Focus (重度虚焦)** | **UFDD-Motion (运动模糊)** | UFDD-Dark (暗光) | **DarkFace (极暗光)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 原厂 `51_hm_d_nw_2nd`（基线） | FP32 上界 | 0.028 | 0.218 | 0.431 / 0.80 | 0.296 / 0.67 | 0.257 / 0.54 | 0.269 / 0.45 | 0.097 / 0.41 |
| **#1 旗舰 `v214_stock_fp003`（真机运行）** | **真实 INT8** | **0.021** | **0.341** | **0.579 / 0.81** | **0.557 / 0.57** | **0.478 / 0.50** | **0.346 / 0.42** | **0.578 / 0.23** |
| 原厂 `51_hm_d_nw_2nd`（高敏档） | FP32 上界 | 0.098 | 0.256 | 0.469 / 0.74 | 0.336 / 0.63 | 0.320 / 0.51 | 0.303 / 0.42 | 0.124 / 0.36 |
| **#2 高灵敏度 `v214_stock_cal`** | **真实 INT8** | 0.108 | **0.398** | **0.615 / 0.68** | **0.602 / 0.49** | **0.492 / 0.40** | **0.407 / 0.35** | **0.628 / 0.13** |
| **#3 小 Pool 备选 `v213_c96_cal`** | **真实 INT8** | 0.070 | 0.370 | 0.565 / 0.76 | 0.593 / 0.55 | 0.472 / 0.47 | 0.365 / 0.40 | 0.488 / 0.18 |

> 核心提升（以日常主力 **#1 旗舰** 在更低误检 `FP=0.021` 下对比原厂 `FP=0.028`）：  
> **人头召回 +14.8%**（`0.431 → 0.579`）、**重度虚焦近翻倍**（`0.296 → 0.557`）、**运动模糊 +22.1%**（`0.257 → 0.478`）、**极暗光提升近 6 倍**（`0.097 → 0.578`）。

### 实测对比图一览

#### 1. 3,018 张全量真实 Acuity INT8 柱状图对比
![3018图真实INT8对比原厂2nd](images/benchmark_int8_vs_stock.svg)

#### 2. 720 张离线 CAMTEST A/B 命中率对比（人像 / 重度虚焦 / 极暗夜景 / 难负样本）
![CAMTEST 720图离线A/B对比](images/camtest_ab_summary.svg)

#### 3. 16 组典型场景同阈值（`@FP 0.03`）逐图视觉对比（左：原厂 2nd ｜ 右：自研 V2.14）
> 从上到下依次为：**日常人像/遮挡 (`portrait`)**、**重度大光圈虚焦 (`defocus`，原厂 4 组全 0 检出，V2.14 全部稳框)**、**极暗夜景 (`dark`，原厂全 0 检出，V2.14 稳起框)**、**难负样本 (`neg`，原厂将狗误检为人像，V2.14 零误检)**。

![原厂2nd与自研V2.14十六场景视觉对比](images/compare_stock_vs_v214.jpg)

---

## 二、预编译 `.nb` 模型版本说明（GitHub Releases 下载）

前往本仓库 **[Releases](https://github.com/1RHorizon/lumix-s5m2x-ai-af/releases)** 下载对应 `.nb` 文件（仅含自训权重，不含任何松下固件）：

| 版本 | 文件名 | 大小 / `pool.size` | 推荐场景 |
|---|---|---|---|
| **#1 旗舰主力（推荐）** | `v214_stock_fwqat_ma_fp003_nofold_timvx_0x10014.nb` | `1,299,520 B` / `762,880 B` | **日常人像首选**；极低误检（`FP=0.021`），真机 `Ver. 3.0` 实刷稳定运行 |
| **#2 高灵敏度** | `v214_stock_fwqat_ma_cal_nofold_timvx_0x10014.nb` | `1,299,520 B` / `762,880 B` | 极暗光、背影、远景高召回优先（误检率略高于 #1，接近原厂高敏档） |
| **#3 保守小 Pool** | `v213_c96_fwqat_ma_cal_timvx_0x10014.nb` | `1,344,384 B` / `615,808 B` | `pool.size` 严格小于原厂 2nd（`677,376 B`），作为保守内存兜底选项 |

所有 `.nb` 均已通过 `tools/verify_vpmn.py` 全 16 段校验（`version=0x00010014`, `hw_target=0x84`, `feat_db=0x23`, `SH=3`, `empty_ops=0`）。

---

## 三、快速刷机流程（S5M2X V2.7）

> ⚠️ **风险声明**：本仓库**不提供**成品 `.upd` 刷机包、松下官方固件或 AES 密钥。你需要用**自己的官方 `S5m2XV27.bin`**、**自己相机导出的 `S5M2XF.TXT`** 及 **自己提取的机身 AES 密钥**，在本地通过 [tools/pack_full_upd.py](tools/pack_full_upd.py) 生成专属于你机身的刷机包。  
> **完整图文级防踩坑指南请务必先精读 → [docs/FLASHING-GUIDE.md](docs/FLASHING-GUIDE.md)**。

### 核心步骤速览

1. **安装最小依赖**：
   ```bash
   pip install -r requirements.txt
   ```
2. **校验下载的 `.nb` 完整性**：
   ```bash
   python tools/verify_vpmn.py <model>_timvx_0x10014.nb
   ```
3. **EEPROM 五区双备份 + 开启 `policy = 1`**（仅首次需要进服务模式）：
   - 拔 USB → 关机 → 按住 `PLAY + AF-ON` 开机进服务模式 → `ROM BACKUP → DSC→SD` 导出 `S5M2XU/A/F/K/X.TXT` 两遍核对 SHA-256 并异地双备份。
   - 按 [FLASHING-GUIDE.md](docs/FLASHING-GUIDE.md) 将 `S5M2XF.TXT` 中 `eep_fix+0x1801A`（`Hc00` 行第 14 值 `Ld`）由 `0000` 改为 `0001` 写回相机。
4. **本地生成 58 组件白名单全量刷机包**（白名单硬锁仅修改 `eep_fix` + 单槽 `hm_d_nw_2nd`，其余 56 个官方组件原密文逐字节直通 + 7 项落地前硬审计）：
   ```bash
   export LUMIX_AES_KEY="<你自行提取的32位hex密钥>"

   # (1) 先打无害探针包（不改模型，仅嵌入 policy=1，建议先刷它验证流程）
   python tools/pack_full_upd.py build \
     --pkg work/S5m2XV27.bin \
     --eep-fix-txt work/S5M2XF.TXT \
     --policy 1 --version 0x0280 \
     --out work/S5M2X_full_0280_probe.upd

   # (2) 打旗舰 AI 模型包（hm_d_nw_2nd，高 12 位版本号递增为 0x0300）
   python tools/pack_full_upd.py build \
     --pkg work/S5m2XV27.bin \
     --eep-fix-txt work/S5M2XF.TXT \
     --policy 1 --version 0x0300 \
     --slot hm_d_nw_2nd \
     --nb work/v214_stock_fwqat_ma_fp003_nofold_timvx_0x10014.nb \
     --allow-over-pool \
     --out work/S5M2X_full_0300_v214_fp003.upd

   # (3) 同步预制原厂回滚包（保留 policy=1，版本号高于测试包）
   python tools/pack_full_upd.py build \
     --pkg work/S5m2XV27.bin \
     --eep-fix-txt work/S5M2XF.TXT \
     --policy 1 --version 0x0390 \
     --out work/S5M2X_full_0390_rollback_stock.upd
   ```
5. **机内格式化 SD 卡槽 1 → 菜单升级**（最关键避坑点！）：
   - 先用相机自身 **`MENU → 设置 → 卡格式化 → 卡槽 1`** 格式化 SD 卡；
   - 将探针包拷至 SD 卡根目录并命名为 **`S5M2XV28.BIN`**（核对精确 `179,207,168 B` 并安全弹出）→ 满电拔 USB → **`MENU → 设置 → 版本显示 → 固件更新`**；
   - 升至 `Ver. 2.8` 后，删旧包拷入 **`S5M2XV30.BIN`**（旗舰模型包），直接再走一次菜单更新（因 `policy=1` 已持久化在全量包 `eep_fix` 中，**无需重进服务模式**）即可完成升级！

---

## 四、仓库结构

```text
lumix-s5m2x-ai-af/
├── LICENSE                         # 代码 MIT / 模型权重与文档 CC BY-NC 4.0
├── README.md                       # 项目总览与快速入门
├── requirements.txt                # 运行依赖
├── tools/                          # 开箱即用的刷机打包与校验工具（零外部路径依赖）
│   ├── pack_full_upd.py            # 主力：58 组件白名单全量 UPD 构建与 7 项硬审计
│   ├── verify_vpmn.py              # VPMN/NBG 16 段、版本、pool 与 SH/NN/TP 算子校验
│   ├── decrypt_upd.py              # 官方 UPD 解密与组件 SHA-256 校验
│   ├── pack_partial_upd.py         # VPMN/密钥/版本共用校验库
│   ├── lumix_aes5.py               # 5 轮 AES-128-CBC（MIT，源自 lumix-s5m2x-research）
│   └── upd_format.py               # LUMIX UPD v3 容器解析/重建（MIT，源自 lumix-s5m2x-research）
├── ai_model/                       # 完整模型结构、相机域增强、训练、仿真评测与 NBG 编译链
│   ├── models/model_v2.py          # S5M2XShuffleYOLOX + 固件导出折叠 / CLE
│   ├── datasets/camera_aug.py      # 深度分层光学虚焦 / 暗光 / V-Log / NV12 增强
│   ├── datasets/LICENSES.md        # 训练集与教师模型许可说明
│   ├── train/train_v2.py           # 主训练脚本（--fw-contract、EMA、QAT）
│   ├── train/qat_fake.py           # 伪量化 QAT 模块
│   ├── audit/fw_sim.py             # 固件逐指令口径离线仿真器
│   ├── audit/eval_sweep.py         # 多档 HardNeg FP/img 评测脚本
│   └── compiler/                   # ONNX 导出、TIM-VX 0x00010014 NV12 桥接与编译脚本
├── docs/
│   ├── FLASHING-GUIDE.md           # 详细刷机、回滚与菜单报错排查手册
│   ├── BENCHMARKS.md               # 3,018 图全量 INT8 评测详情与选型建议
│   └── NPU-DECODE-CONTRACT.md      # S5M2X V2.7 VIP-NPU 解码契约反汇编实证
└── images/                         # 评测对比图与 16 场景视觉 A/B 图
    ├── benchmark_int8_vs_stock.svg
    ├── camtest_ab_summary.svg
    └── compare_stock_vs_v214.jpg
```

---

## 五、特别鸣谢与许可

### 特别鸣谢（Special Thanks）

衷心感谢 **[doubleloves/lumix-s5m2x-research](https://github.com/doubleloves/lumix-s5m2x-research)** 的原作者（**B站：[醒目不醒目](https://search.bilibili.com/upuser?keyword=%E9%86%92%E7%9B%AE%E4%B8%8D%E9%86%92%E7%9B%AE)**）！

本项目能够从模型训练最终走向 S5M2X 真机实刷，完全建立在原作者极具开拓性的开源底层逆向研究之上，包括但不限于：
- LUMIX UPD v3 固件容器解析与重建工具（[upd_format.py](tools/upd_format.py)，MIT）；
- 5 轮 AES-128-CBC 加解密实现与盲扫取钥方法（[lumix_aes5.py](tools/lumix_aes5.py)，MIT）；
- `eep_fix+0x1801A`（`policy=1`）跳过外层 ECDSA 验签机制、固件分区风险分级与 VPMN NBG 容器格式逆向分析。

没有原作者无私公开的详尽文档与工具链，就不可能有本项目的落地。强烈推荐关注并 Star 原作者仓库：https://github.com/doubleloves/lumix-s5m2x-research ！

### 许可协议与免责声明

- **许可协议**：详见 [LICENSE](LICENSE)——**代码 MIT**，**模型权重（`.nb`/`.pt`）与文档 CC BY-NC 4.0（仅供个人非商业学习与自用研究，禁止任何商业售卖）**。
- **免责声明**：本仓库不包含任何松下官方固件二进制、密钥或私密备份。刷写相机存在不可逆风险，请严格按 [docs/FLASHING-GUIDE.md](docs/FLASHING-GUIDE.md) 做好 EEPROM 双备份并在满电状态下操作，一切风险由使用者自行承担。
