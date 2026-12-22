# LUMIX DC-S5M2X 自研 AI 人像对焦模型（`hm_d_nw_2nd`）

> 适用机身：**Panasonic LUMIX DC-S5M2X (`MC8223X`, V2.7 `0x0274`)** 与 **DC-S5M2 (`MC8223`, V3.7 `0x0374`)**（两款双生机型全部 7 个 NPU 模型逐字节一致，[pack_full_upd.py](tools/pack_full_upd.py) 已原生支持双机型打包与审计，均已完成真机实刷）。  
> 本项目使用 **NVIDIA RTX 5090 (32 GB)** 训练并量化编译 `hm_d_nw_2nd` 人体 + 人头检测模型，重点提升**大光圈重度虚焦、夜景暗光、运动模糊、±30°–±60° 歪头/斜拍及遮挡/侧脸**场景下的检出率。  
> **最新版本 `v1.2.0`（`V2.16-rot14 normal` 零量化损耗版）**：修复 Acuity PTQ `moving_average` 导致的 5–8 个点 INT8 量化掉点与真机 `obj` Sigmoid `in_zp=255` 边界缺陷，切回全局 min-max（`--algorithm normal`）后，**真实 INT8 推理追平浮点精度**——**推荐主力 `#1 normal_cal`（匹配机内下游 `30% / 70%` 发布门限）**在 3,018 图真实 INT8 上重度虚焦达 **`66.8%`**、运动模糊 **`56.6%`**、暗光 **`44.8%`**、极暗夜景 **`61.2%`**、人头 **`62.9%`**、人体找到率 **`40.8%`**，同时保留 **±45° 斜拍 `78.9% / 77.0%`** 与 MOT17 低闪断率（`flick/100=1.96`）。  
> **真机验证**：已完成 S5M2X V2.7（`0x0300 / 0x0310`）与社区 S5M2 V3.7（`0x0390`，见 Issue #1）实刷验证，`v1.2.0` 沿用完全一致的架构、容器与 `pool=762,880 B` 内存规格。  
> **特别鸣谢**：底层固件格式与刷写机制基于 **[doubleloves/lumix-s5m2x-research](https://github.com/doubleloves/lumix-s5m2x-research)**（**B站：醒目不醒目**），详见[特别鸣谢](#七特别鸣谢与许可)。

---

## 一、评测方法与结果

### 评测口径
1. **官方基线来源**：S5M2X 原厂 `51_hm_d_nw_2nd` 的 NBG 包无法直接在 PC 仿真器运行。本项目从官方 V2.7 固件中提取 `51_hm_d_nw_2nd` 的 122 层权重并转换为等价 **PyTorch 模型（FP32）**，再按反汇编还原的 S5M2X V2.7 解码规则（2 路 NV12 输入、左上角对齐 Letterbox、`score > 0.15`、按类 NMS `0.30`、每类 Top-10）进行离线评测。
2. **两类数据的对比口径**：
   - **3,018 张主基准（下表与图 1）**：自研模型为 **Acuity 5.21.1 真实整图 INT8 推理结果**，官方基线为**解包转换后的 PyTorch FP32 结果**（未计入原厂 INT8 量化损失）。
   - **720 张场景 A/B 与 204 图旋转斜拍测试（图 2–图 5）**：官方与自研模型均在 **PyTorch 导出 + 输出 UINT8 量化 + 固件解码** 的同一口径下，统一对齐相同误检率（`HardNeg FP = 0.03`）逐图对比。
3. **训练与编译环境**：使用 **NVIDIA RTX 5090 (32 GB)** 完成训练与筛选，通过 VeriSilicon Acuity 5.21.1 + TIM-VX v1.1.50 编译为相机原生 `0x00010014` `.nb` 模型。

### 3,018 张主基准：自研真实 INT8 对比原厂（解包 PyTorch FP32）

| 模型 | 评测精度 | 无人图误检 (`FP/img`) | 人体找到率 (`FG-Body`) | 人头召回/精确 (`FG-Head`) | **重度虚焦 (`UFDD-Focus`)** | **运动模糊 (`UFDD-Motion`)** | 暗光 (`UFDD-Dark`) | **极暗夜景 (`DarkFace`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 原厂 `51_hm_d_nw_2nd`（高敏档） | 解包 PyTorch FP32 | 0.098 | 0.256 | 0.469 / 0.74 | 0.336 / 0.63 | 0.320 / 0.51 | 0.303 / 0.42 | 0.124 / 0.36 |
| **#1 推荐主力 `v216_rot14_normal_cal`（v1.2.0）** | **真实 Acuity INT8** | **0.106** | **0.408** | **0.629 / 0.68** | **0.668 / 0.51** | **0.566 / 0.44** | **0.448 / 0.35** | **0.612 / 0.12** |
| 原厂 `51_hm_d_nw_2nd`（低误检档） | 解包 PyTorch FP32 | 0.028 | 0.218 | 0.431 / 0.80 | 0.296 / 0.67 | 0.257 / 0.54 | 0.269 / 0.45 | 0.097 / 0.41 |
| **#2 低误检保守档 `v216_rot14_normal_fp003`（v1.2.0）** | **真实 Acuity INT8** | **0.021** | **0.361** | **0.599 / 0.79** | **0.645 / 0.58** | **0.528 / 0.51** | **0.408 / 0.43** | **0.566 / 0.23** |

以推荐主力 **#1 `v216_rot14_normal_cal`（`v1.2.0`, `c = -1.517`）**对比原厂同档：
- 日常人头召回：`46.9% → 62.9%`（**`+16.0%`**）｜ 人体找到率：`25.6% → 40.8%`（**`+15.2%`**）
- 重度虚焦：`33.6% → 66.8%`（**`+33.2%`**）｜ 运动模糊：`32.0% → 56.6%`（**`+24.6%`**）
- 暗光 / 极暗夜景：`UFDD-Dark 30.3% → 44.8%`（**`+14.5%`**），`DarkFace 12.4% → 61.2%`（**`+48.8%`**）
- ±45° 斜拍（204 人像同口径 `@FP 0.03`）：`+45°: 19.1% → 78.9%`（**`+59.8%`**），`-45°: 22.5% → 77.0%`（**`+54.5%`**）
- **为什么默认推荐 `#1 normal_cal` 而非 `#2 normal_fp003`**：反汇编确认 S5M2X 固件在 `0.15` 解码阈值下游还存在 **`30% / 70%` 发布门限（`0x6FF4A0`）**；`normal_fp003`（`c = -2.860`）为压低误检把边缘斜拍人头压到了 `0.33~0.38` 临界线，实拍稍降对比度容易被下游门过滤，而 `normal_cal`（`c = -1.517`）把同批目标整体抬升至 **`0.66~0.95`**，在真机上更充分释放模型召回能力。

> 注：`FG-Head` 采用 CrowdHuman 验证集（含大量单图 20–50 人的密集远景人群），而固件解码器硬性限制每类最多输出 Top-10 个框；去除 Top-10 截断上限后，`FG-Head` 召回率达 **~80%**（日常单/多人像主目标命中率为 **94.4%**；MOT17 5,316 帧时序稳定性评测与 `V2.14` 历史对照数据详见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)）。

### 对比图表

#### 1. 3,018 张主评测柱状图（自研 V2.16-rot14 真实 Acuity INT8 vs 原厂解包 PyTorch FP32）
![3018图真实INT8对比原厂2nd](images/benchmark_int8_vs_stock.svg)

#### 2. 相机歪拍 / 斜拍鲁棒性（204 张人像，0°–270° 固件解码同口径 `@FP 0.03`）
![旋转斜拍鲁棒性对比](images/benchmark_rotation_vs_stock.svg)

#### 3. 720 张离线场景 A/B 命中率（PyTorch 导出 + 固件解码同口径 `@FP 0.03`）
![CAMTEST 720图离线A/B对比](images/camtest_ab_summary.svg)

#### 4. LUMIX S5M2X 实拍原片 & 运动视频逐帧对比
> **① LUMIX S5M2X 实拍 6K30p 原片（`P1085919.MOV`，720 帧 / 24s）**：左为**原厂 `51_hm_d_nw_2nd` 出厂态**，右为**自研 `V2.16-rot14 v1.2.0` #1 旗舰**（2 路 NV12 + 精确固件解码同帧对比）。在 **90° 大幅度弯腰低头、背影快速奔跑与大光圈重度虚化背景人群**下，实现全片 **`100.0%` 人体锁定 / `99.3%` 人头锁定**，帧均检出由 `Body 1.62 / Head 1.50` 跃升至 **`Body 2.66 / Head 1.90`**（同步稳锁虚化背景目标），最长连续丢头与闪断次数双双减半（`8f → 4f`、`4 → 2`）（完整 24 秒 30fps 高清对比视频：[P1085919_AB_Stock_vs_V216_v120.mp4](https://github.com/1RHorizon/lumix-s5m2x-ai-af/releases/download/v1.2.0/P1085919_AB_Stock_vs_V216_v120.mp4)）：
>
> ![S5M2X实拍6K原片对比](images/real_s5m2x_P1085919_stock_vs_v216.gif)
>
> **② DanceTrack 公开运动验证集同口径逐帧对比**（左：原厂解包 PyTorch `@FP 0.03` ｜ 右：自研 `V2.16-rot14` `@FP 0.03`）：
> - **室内暗光快速甩头与遮挡**（`dancetrack0004`，55 帧平均检出：原厂 `Body 0.24 / Head 0.15` vs 自研 **`Body 4.11 / Head 1.95`**）
>
> ![室内舞蹈运动对比](images/motion_studio_stock_vs_v216.gif)
>
> - **舞台紫光远景旋转**（`dancetrack0030`，55 帧平均检出：原厂 `Body 0.00 / Head 0.00` vs 自研 **`Body 3.25 / Head 1.82`**）
>
> ![舞台旋转运动对比](images/motion_stage_stock_vs_v216.gif)

#### 5. 16 组典型场景静态照片对比（左：原厂解包 PyTorch `@FP 0.03` ｜ 右：自研 V2.16-rot14 `@FP 0.03`）
> 由上至下分为 4 组：**日常人像/遮挡 (`portrait`)**、**重度虚焦 (`defocus`)**、**极暗夜景 (`dark`)**、**无人负样本 (`neg`)**。

![原厂2nd与自研V2.16十六场景视觉对比](images/compare_stock_vs_v216.jpg)

---

## 二、预编译 `.nb` 模型版本（Releases 下载）

前往 **[Releases](https://github.com/1RHorizon/lumix-s5m2x-ai-af/releases)** 下载对应 `.nb` 文件（仅含自训模型权重，不含任何松下官方固件）：

| 版本 | 文件名 | 文件大小 / `pool.size` | 适用场景 |
|---|---|---|---|
| **#1 推荐主力（v1.2.0，默认首选）** | `v216_stock_rot14_normal_cal_nofold_timvx_0x10014.nb` | `1,299,520 B` / `762,880 B` | **综合首选（`c = -1.517`）**；最匹配机内下游 `30%/70%` 门限，斜拍/虚焦/运动/暗光均稳出高分（虚焦 `66.8%` / 运动 `56.6%` / 暗光 `44.8%` / 极暗 `61.2%` / 人头 `62.9%`） |
| **#2 低误检保守档（v1.2.0）** | `v216_stock_rot14_normal_fp003_nofold_timvx_0x10014.nb` | `1,299,520 B` / `762,880 B` | 极复杂杂物背景、对零误检要求极高时选用（`FP=0.021`，`c = -2.860`；斜拍边缘目标较 `#1` 保守） |

> **历史版本撤回说明**：早期 `v1.0.0` / `v1.1.0` 使用 `moving_average` 量化（含 `obj` Sigmoid `in_zp=255` 边界截断与 NV12 亮度增益 `1.26×` 缺陷，真机易导致 VIP-NPU 不出框），已全部撤回；请统一使用 **`v1.2.0`（`normal` 无损量化版）**。

所有 `.nb` 均已通过 `tools/verify_vpmn.py` 全部 16 段容器与算子校验（`version=0x00010014`, `hw_target=0x84`, `feat_db=0x23`, `SH=3`, `empty_ops=0`）。

---

## 三、S5M2X 固件内置 AI 模型与后续规划

Panasonic LUMIX DC-S5M2X V2.7 固件在 VeriSilicon VIP-NPU 上共内置 **7 个独立主体检测模型槽位**（`50_hm_d_nw_1st` 至 `56_hm_d_nw_7th`）。这 7 个槽位共用相同的容器版本（`VPMN 0x00010014`）、输入格式（2 路 NV12：`320×256` Y + `320×128` UV）及定长 Flash 槽位（`0x160000` / `1,441,792 B`），仅类别数与权重不同。

当前已完成并真机验证人物槽位（`hm_d_nw_2nd`），**后续会继续对其余槽位进行数据构建、训练与适配**（打包工具 [tools/pack_full_upd.py](tools/pack_full_upd.py) 已原生支持 `--slot hm_d_nw_1st..7th`）：

| 槽位 | 固件组件名 | 固件内部模型名 | 输出张量（类别数） | 原厂 `pool.size` | 对应主体 / 用途 | 当前进度 |
|---|---|---|---|---:|---|---|
| 1st | `50_hm_d_nw_1st` | `nanodetanimal4class_uint8_NCHW` | `[9, 1680, 1]`（4 类） | `677,376 B` | **动物（Animal）** | 计划中 |
| **2nd** | **`51_hm_d_nw_2nd`** | **`nanodethuman2classprecision_uint8_NCHW`** | **`[7, 1680, 1]`（2 类）** | **`677,376 B`** | **人物（Human：人体 + 人头）** | **✅ 已发布（v1.2.0 `V2.16-rot14 normal`）** |
| 3rd | `52_hm_d_nw_3rd` | `nanodetABeye_uint8_NCHW` | `[7, 1680, 1]`（2 类） | `677,376 B` | **动物眼 + 鸟眼（Animal/Bird Eye，已解包实测：`c0=动物眼 / c1=鸟眼`）** | 计划中 |
| 4th | `53_hm_d_nw_4th` | `nanodettrain_uint8_NCHW` | `[8, 1680, 1]`（3 类） | `815,488 B` | **汽车（Car）** | 计划中 |
| 5th | `54_hm_d_nw_5th` | `nanodettrain_uint8_NCHW` | `[7, 1680, 1]`（2 类） | `677,376 B` | **摩托车（Motorcycle）** | 计划中 |
| 6th | `55_hm_d_nw_6th` | `nanodettrain_uint8_NCHW` | `[7, 1680, 1]`（2 类） | `677,376 B` | **火车（Train）** | 计划中 |
| 7th | `56_hm_d_nw_7th` | `nanodettrain_uint8_NCHW` | `[7, 1680, 1]`（2 类） | `677,376 B` | **飞机（Airplane）** | 计划中 |

> 说明：
> 1. 4th–7th 的固件内部名称同为 `nanodettrain_uint8_NCHW`（松下 V2.2 载具模型的统一工程名），实际分别对应汽车、摩托车、火车、飞机四个主体识别槽位；其中各槽位的具体细类索引映射会在对应模型训练前结合固件反汇编逐一核验（详见 [docs/NPU-DECODE-CONTRACT.md](docs/NPU-DECODE-CONTRACT.md)）。
> 2. 除上述 7 个 VIP-NPU 主体检测模型外，S5M2X 固件内另有一套运行在 CEVA DSP 上的精细人脸/瞳孔检测栈（`34_hm_c_ddr` / `35_hm_d_ddr`），因缺乏公开编译器，暂不在本项目的模型重训范围内。

---

## 四、刷写步骤（S5M2X V2.7）

> ⚠️ **注意**：本仓库不提供松下官方固件、成品 `.upd` 刷机包或 AES 密钥。用户需使用自己的官方 `S5m2XV27.bin`、本机导出的 `S5M2XF.TXT` 及自行提取的 AES 密钥，在本地通过 [tools/pack_full_upd.py](tools/pack_full_upd.py) 生成刷机包。  
> 完整流程与常见报错排查见 **[docs/FLASHING-GUIDE.md](docs/FLASHING-GUIDE.md)**。

1. **安装依赖（仅需 `numpy`）**：
   ```bash
   pip install -r requirements.txt
   ```
2. **校验下载的 `.nb` 文件**：
   ```bash
   python tools/verify_vpmn.py <model>_timvx_0x10014.nb
   ```
3. **备份 EEPROM 五区并开启 `policy = 1`**（仅首次需要进入服务模式）：
   - 拔掉 USB → 关机 → 按住 `PLAY + AF-ON` 开机进入服务模式 → `ROM BACKUP → DSC→SD` 导出 5 个 `.TXT` 并异地双备份；
   - 按 [FLASHING-GUIDE.md](docs/FLASHING-GUIDE.md) 将 `S5M2XF.TXT` 中 `Hc00` 行第 14 个值由 `0000` 改为 `0001` 写回相机。
4. **本地打包**（白名单仅修改 `eep_fix` 与单槽 `hm_d_nw_2nd`，其余 56 个官方组件原密文直通，落盘前自动执行 7 项审计）：
   ```bash
   export LUMIX_AES_KEY="<你自行提取的32位hex密钥>"

   # (1) 无害探针包（不改模型，验证菜单升级与 policy=1 持久化，对应 S5M2XV28.BIN）
   python tools/pack_full_upd.py build \
     --pkg work/S5m2XV27.bin \
     --eep-fix-txt work/S5M2XF.TXT \
     --policy 1 --version 0x0280 \
     --out work/S5M2X_full_0280_probe.upd

   # (2) 旗舰 AI 模型包（V2.16-rot14 normal v1.2.0，对应 S5M2XV31.BIN）
   python tools/pack_full_upd.py build \
     --pkg work/S5m2XV27.bin \
     --eep-fix-txt work/S5M2XF.TXT \
     --policy 1 --version 0x0310 \
     --slot hm_d_nw_2nd \
     --nb work/v216_stock_rot14_normal_fp003_nofold_timvx_0x10014.nb \
     --allow-over-pool \
     --out work/S5M2X_full_0310_v216_normal_fp003.upd

   # (3) 原厂回滚包（保留 policy=1，对应 S5M2XV39.BIN）
   python tools/pack_full_upd.py build \
     --pkg work/S5m2XV27.bin \
     --eep-fix-txt work/S5M2XF.TXT \
     --policy 1 --version 0x0390 \
     --out work/S5M2X_full_0390_rollback_stock.upd
   ```
5. **机内格式化卡槽 1 并通过菜单升级**：
   - 先使用机身 **`MENU → 设置 → 卡格式化 → 卡槽 1`** 格式化 SD 卡（避免菜单误报“未找到固件更新文件”）；
   - 将探针包（S5M2X 命名 `S5M2XV28.BIN` / S5M2 命名 `S5m2_V38.bin`）拷至 SD 卡根目录（核对大小精确 `179,207,168 B` 并安全弹出），满电拔 USB 进 **`MENU → 设置 → 版本显示 → 固件更新`**，走完进度条自动重启；
   - 删除探针包，拷入模型包（`S5M2XV30.BIN` / `S5m2_V39.bin`）再次通过菜单升级（无需重进服务模式），走完进度条自动重启即完成刷写。
   - **重要说明（版本显示不变属正常）**：机内菜单“版本显示”和升级器版本门下限都硬编码在原厂 `compress_pr` 代码内，本项目刻意保留 `compress_pr` 原厂不动，因此**刷完后菜单仍显示 `Ver. 2.7`（S5M2X）或 `Ver. 3.7`（S5M2）属完全正常现象**。可通过 `ROM BACKUP` 查 `eep_fix +0x181E2` 版本戳确认写入完成，并用**±45° 斜拍 / 暗光 / 轻微失焦人像**做 A/B 对照验证 NPU 模型生效（详见[使用须知](#五使用须知与常见问题)）。

---

## 五、使用须知与常见问题

1. **适用机型、版本号行为与官方更新影响**
   - **已真机实刷验证**：**Panasonic LUMIX DC-S5M2X（`MC8223X`）V2.7（`0x0274`）** 与 **DC-S5M2（`MC8223`）V3.7（`0x0374`，社区实刷验证，见 Issue #1）**。
   - **S5M2（`MC8223`）V3.7 打包注意点**：
     - 必须使用 **S5M2 自己的官方 `S5m2_V37.bin`、S5M2 机型 AES 密钥（与 S5M2X 不同）及本机 EEPROM 备份**，严禁跨机型混刷；
     - 打包版本号需高于 `0x0374`（例如 `0x0380` / `0x0390`），SD 卡文件名对齐官方习惯（如 `S5m2_V38.bin`）；
     - `pack_full_upd.py` 已内置 `EXPECTED_MODELS = ("MC8223", "MC8223X")` 与 `eep_fix +0x181E2` 版本戳同步，直接支持 S5M2 打包与全部 7 项审计。
   - **不支持其他机型**：**请勿用于 S9、G9M2、GH7 等其他松下机型或低版本固件**。
   - **为什么刷完后菜单“版本显示”不变？会影响后续官方更新吗？**
     - 松下机内菜单的“版本显示”及升级器版本门下限 `[ctx+0x14]` 均编译在 `compress_pr` 固件代码内，**不读 UPD 包头，也不读 `eep_fix` 版本戳**。因为本方案只替换 `51_hm_d_nw_2nd`、完全不改动 `compress_pr`，所以刷完后菜单依旧显示 `Ver. 2.7` / `Ver. 3.7` 是**完全正常现象**。
     - **附带好处**：机身版本门下限同样停留在原厂 `0x0274` / `0x0374`，**不会锁死或挡住日后松下发布的官方高版本更新（如 V2.8 / V3.8）**，回滚原厂模型也不需要额外降级操作。
   - **如何验证新 NPU 模型生效？（重要：拍屏测试不准，请以真实拍摄为准）**
     - **⚠️ 为什么不建议用“相机翻拍电脑/手机屏幕”作为性能评测依据？**
       1. **暗部对比度坍塌**：显示器背光漏光与环境反光会把极暗画面黑底整体抬灰（实测原图在 Vivante 仿真器中 `0.852` 的暗光人头，翻拍屏幕图会因泛灰直接掉到 `0`）；
       2. **成像画质失真**：屏幕像素网格摩尔纹、PWM 频闪与二次伽马变换会严重破坏边缘特征，导致斜拍/弱光目标置信度异常跌落；
       3. **无法还原真实对焦工况**：静态翻拍图无法体现大光圈真实光学虚焦（失焦拉风箱）、真实传感器暗光信噪比与 `AF-C` 连续动态追焦表现，且清晰正脸会被机内未改动的 **CEVA DSP 人脸/人眼栈**兜底，容易混淆两套栈的各自贡献。
     - **✅ 推荐的真实拍摄验证方法**：
       1. **真实暗光 / 虚焦 / 背影真人实拍**：在室内弱光或大光圈故意失焦状态下，对着**真人背影、后脑勺、低头弯腰或快速走动/转身**（避开清晰正脸，排除 CEVA DSP 干扰），观察四角括号人头框与人体框的起框速度和连续跟框稳定性；
       2. **刷写回执校验（EEPROM）**：刷完后进服务模式 `ROM BACKUP` 导出 `eep_fix`，`+0x181E2/+0x181E4` 会同步变为打包时指定的 `--version`（如 `0x0310` / `0x0390`），确认全量写入流程完整执行；
       3. 若仅想快速确认 NPU 槽位是否活着，也可辅助参考 [images/verify_on_camera.jpg](images/verify_on_camera.jpg) 中的 `3. Heavy Defocus`（重度虚焦无人脸特征，仅 VIP-NPU 能出框），但**切勿把翻拍屏幕的出框数量当作真实实拍精度对比**。

2. **发挥模型最佳效果的机内设置建议**
   - **优先刷 `#1 normal_cal`（`c = -1.517`）**：实测该工作点最契合松下机内下游 `30% / 70%` 置信门限，在倾斜/遮挡/暗光下不易被下游门卡掉；
   - **对焦模式与主体选择**：`AF-C` + 全区域/自动检测 + `[检测被摄体] = 人物`（拍摄背影/大幅运动/暗光人像时，优先关注四角括号人头/人体框，避免强行依赖小目标瞳孔十字）；
   - **暗光实时取景增益**：暗光环境下建议开启 **`实时取景增强（Live View Boost）`** 或保持适当取景曝光亮度——VIP-NPU 读取的是 ISP 缩放后的 320×256 NV12 实时监视图，过暗欠曝的监视图（例如 M 档强压快门/关恒定预览导致画面全黑）会直接损失输入动态范围；
   - **画幅对齐**：保持常规 3:2 / 16:9 画幅（与模型 `topleft` Letterbox 契约完全对齐）。

3. **功能边界**
   - 本模型**仅替换 VIP-NPU 主体检测器**（负责在 `320×256` 画布上检测人头与人体位置），**不修改**机身相位/DFD 追焦算法、镜头马达驱动策略，也不涉及 CEVA DSP 的二级精细瞳孔识别。
   - 实际收益主要体现在暗光、重度虚焦拉风箱、运动模糊、侧脸/背影及遮挡场景下的起框与持续跟框能力，不会改变镜头本身的机械合焦速度。

4. **为什么不提供成品 `.upd` 刷机包？AES 密钥如何获取？**
   - **版权合规**：成品 `.upd` 固件包中绝大多数内容属于松下专有代码，无法合法二次分发。
   - **硬件安全**：58 组件全量包内的 `eep_fix` 包含每台相机独有的机身序列与校准数据，**严禁刷入他人的全量固件包**，必须使用本机导出的 `S5M2XF.TXT` 在本地打包。
   - **AES 密钥**：需由用户从本人设备自行只读提取，方法请参考上游仓库 **[doubleloves/lumix-s5m2x-research](https://github.com/doubleloves/lumix-s5m2x-research)** 的 `blindkey` 工具。

5. **真机实测覆盖范围与社区反馈**
   - 当前已在真机验证静态拍照与常规对焦场景（`v1.2.0 normal` `pool=762 KB` NPU 稳定运行）；高帧率视频（如 4K60 / Open Gate）、长时间连续录制等极端工况尚待更多实测数据。
   - 欢迎已实刷的用户在 **[Issues](https://github.com/1RHorizon/lumix-s5m2x-ai-af/issues)** 反馈不同镜头与**真实实拍场景**下的体验，也欢迎留言投票下一个希望优先训练的 NPU 模型槽位（动物 `1st` + 动物/鸟眼 `3rd` / 汽车 `4th` / 摩托 `5th` / 火车 `6th` / 飞机 `7th`）。

---

## 六、仓库结构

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
└── images/                         # 最新一版（V2.16-rot14）评测柱状图、运动 GIF 与 16 场景视觉图
    ├── benchmark_int8_vs_stock.svg
    ├── benchmark_rotation_vs_stock.svg
    ├── camtest_ab_summary.svg
    ├── real_s5m2x_P1085919_stock_vs_v216.gif
    ├── motion_studio_stock_vs_v216.gif
    ├── motion_stage_stock_vs_v216.gif
    ├── compare_stock_vs_v216.jpg
    └── verify_on_camera.jpg          # 仅作 NPU 存活性辅助参考（拍屏不准，评测以真实实拍为准）
```

---

## 七、特别鸣谢与许可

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
