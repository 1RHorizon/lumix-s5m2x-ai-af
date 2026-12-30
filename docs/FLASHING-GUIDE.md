# S5M2X V2.7 / S5M2 V3.7 自定义 AI 模型刷写与回滚完整手册

> 适用机身：**Panasonic LUMIX DC-S5M2X (`MC8223X`) V2.7 (`0x0274`)** 与 **DC-S5M2 (`MC8223`) V3.7 (`0x0374`)**  
> **验证范围说明（请务必看清）**：
> - **已真机实刷验证**：
>   - **S5M2X V2.7**：`v1.2.0`（`0x0280 / 0x0300 / 0x0310`）、`v1.4.0`（`0x0340`）以及同 `stock_s4deep` 拓扑包（`0x0470`，`1,390,912 B / pool=762,880 B`）均已在物理真机完成实刷，确认 `policy=1` 跨包持久保留、NPU 正常点亮；最新 **`v1.5.0`**（`0x0480 / S5M2XV48.BIN`）已完成 7/7 全量包审计与 SD 卡交付；
>   - **社区 S5M2 V3.7**（`0x0380 / 0x0390`，见 Issue #1）：已实刷验证 58 组件全量包写入、`policy=1` 跨包持久保留与 `eep_fix` 版本戳更新（当时测试模型为早期已撤回的 `v214 ma`，原帖注明“NPU 模型槽是否真的生效无法直接验证”，`v1.5.0` 在 S5M2 上的直接实拍验证仍待社区反馈）。
> - **当前最新版 `v1.5.0`（`V2.18 S4Deep Dual-View KD`，提供 `balanced` 主力档与 `clean` 零高门误检备选档）离线与真机状态**：采用加深 Stage-4 底座 `stock_s4deep`（`[96,192,384] d=[4,8,5]` 无 SPPF，`173` 层 / `433` 算子：`SH=3 / NN=197 / TP=232 / empty=0`，`1,390,912 B`，与 `v1.4.0` 完全一致的 `pool=762,880 B` 内存规格与 `0x00010014` 容器），已通过 `verify_vpmn.py`、4-Gate 硬件契约与双投毒零残留校验（`diff=0 B`）、全量 4,487 图真实 Acuity 5.21.1 INT8 评测与 2,762 帧逐位 VPMN 实拍盲测；高帧率视频（4K60 / Open Gate）长时间录制等重度工况仍待进一步实拍验证，刷入前请务必做好完整 EEPROM 备份与回滚包准备。
>
> 合规声明：本文档不含固件二进制、AES 密钥、相机序列号或 EEPROM 备份。

---

## 0. 刷前必读：核心原理与实机避坑要点

1. **必须用 58 组件白名单全量包（`179,207,168 B`）**：
   - S5M2X / S5M2 菜单升级器（`MENU → 设置 → 版本显示 → 固件更新`）**拒收 `n=1` 部分包**（会报 `未找到固件更新文件`），要求精确 58 组件完整包与**高 12 位版本号递增**（S5M2X 如 `0x0274 → 0x0280 → 0x0340`；S5M2 如 `0x0374 → 0x0380 → 0x0400`）。
   - [tools/pack_full_upd.py](../tools/pack_full_upd.py) 硬性锁死白名单：**仅修改 `eep_fix`（来自本机 F 区备份）与至多 1 个 NPU 模型槽（`hm_d_nw_*`）**；其余 56–57 个官方组件（包括 `loader1`、`program`、`compress_pr`、`eep_adj`、`kizu_data`、`vkizu_data`、`usbcharge`）**逐字节原样拷贝官方模板包的原始密文、IV、logical 与 SHA-256**，并在落盘前强制过 7 项硬审计（任一项不通过直接拒绝写入）。
2. **严禁跨机型混刷**：
   - S5M2X 必须使用官方 `S5m2XV27.bin` + 本机 `S5M2XF.TXT` + S5M2X 密钥；
   - S5M2 必须使用官方 `S5m2_V37.bin` + 本机 `S5M2F.TXT` + S5M2 密钥（两机型 AES 密钥不同）。
3. **SD 卡务必在相机内格式化**：
   - 即使文件名和包头全部正确，在电脑上格式化的 SD 卡或含杂文件的根目录也常导致菜单瞬间弹出 **`未找到固件更新文件。`**（对话框 `0x240`）。
   - **实机验证解法**：先在机身执行 **`MENU → 设置 → 卡格式化 → 卡槽 1`**（exFAT，128 KB 簇，卷标 `LUMIX`），插电脑后根目录**只放目标那一个刷机文件**，安全弹出后再插回卡槽 1。
4. **`policy=1` 持久化**：
   - 首次通过服务模式把 `eep_fix+0x1801A` 设为 `0x0001` 后，全量包里嵌入本机 `eep_fix`（带 `--policy 1`，且自动保留真机 `+0x1C042='M'`），刷完后 `policy=1` 保持开启——**后续换模型或回滚原厂模型都直接走菜单升级，无需再进服务模式**。
5. **刷写纪律**：
   - 电池电量充足（建议 ≥ 80%）；
   - 拔掉 USB 线、只插 **卡槽 1**；
   - 拷贝完务必在电脑端核对文件大小精确等于 **`179,207,168 B`** 与 SHA-256 一致，再**安全弹出** SD 卡；
   - 升级条走动期间**严禁断电或触碰电源开关**。

---

## 1. 准备工作清单

开始前请确认手头已齐备以下 4 样本地文件（均放进 `.gitignore` 屏蔽的 `work/` 目录）：

1. 对应机型的官方固件包（`179,207,168 B`，来自松下官网）：
   - S5M2X：`work/S5m2XV27.bin`（V2.7 `0x0274`）
   - S5M2：`work/S5m2_V37.bin`（V3.7 `0x0374`）
2. 从本机提取的 **32 位十六进制 AES-128 密钥**（参考上游 `lumix-s5m2x-research` 的 `blindkey` 只读工具，仅走环境变量 `LUMIX_AES_KEY`，绝不写入文件）；
3. 本机导出的 5 区 EEPROM 备份（S5M2X 为 `work/S5M2XF.TXT`，S5M2 为 `work/S5M2F.TXT`）；
4. 从本仓库 [Releases](https://github.com/1RHorizon/lumix-s5m2x-ai-af/releases/tag/v1.5.0) 下载的 **`v1.5.0`** `.nb` 模型文件（主力推荐 `v218_s4deep_dualview_balanced_timvx_0x10014.nb`，或零高门误检备选 `v218_s4deep_dualview_clean_timvx_0x10014.nb`），先做 SHA-256 与 VPMN 容器双校验：
   ```bash
   # 核对 SHA-256：
   #   balanced 主力档应为 437363f988c85e83c0576867696f843c58507563aa8b2a4c78d929a1ee198930
   #   clean    备选档应为 96539194fa504e58887f40478558d9d508da755d52b714e8a44a0d9fc06cfe5b
   shasum -a 256 work/v218_s4deep_dualview_balanced_timvx_0x10014.nb

   # VPMN 16 段容器与算子校验
   python tools/verify_vpmn.py work/v218_s4deep_dualview_balanced_timvx_0x10014.nb
   ```
   确认输出全部 `PASS`，且 `version=0x00010014`、`hw_target=0x84`、`feat_db=0x23`、`pool.size=762,880`、`SH=3`、`NN=197`、`TP=232`、`empty=0`。

---

## 2. 步骤 1：EEPROM 五区双备份（必做）

1. 拔掉 USB 线，关闭相机。
2. 插入 SD 卡（卡槽 1），按住 **`PLAY`（机身左下回放三角键）+ `AF-ON`** 不放，同时打开电源开关，进入服务模式。
3. 在菜单选择 `ROM BACKUP → DSC→SD`，导出 5 个 EEPROM 备份文件（S5M2X 为 `S5M2XU/A/F/K/X.TXT`，S5M2 为 `S5M2U/A/F/K/X.TXT`）。
4. 建议连续导出两遍，拷贝到电脑核对两遍的 SHA-256 完全一致，并在电脑/云盘以外做好**异地双备份**（这是你机身的唯一校准与恢复底牌）。

---

## 3. 步骤 2：首次开启 `policy = 1`（跳过外层 ECDSA 验签）

1. 复制一份本机 F 区文件（S5M2X 为 `S5M2XF.TXT`，S5M2 为 `S5M2F.TXT`，保留原版不动）。
2. 打开副本，找到 **`Hc00`** 这一行（对应 `eep_fix + 0x18000`），将第 14 个 16 进制字（从 `L0` 数起的 **`Ld`** 列，即 `eep_fix + 0x1801A`）从 **`0000`** 改为 **`0001`**。
3. 核对 diff 确认整份文件**仅改动该 1 个字节**，拷回 SD 卡根目录。
4. 进服务模式执行 `ROM BACKUP → SDALL→DSC(FORCE)` 写回，再重新导出一次 F 区文件核对写入成功且无多余字节变动。

---

## 4. 步骤 3：本地构建探针包、模型包与回滚包

请**严格按自己机型**复制对应一节的整套命令（以下版本号与第 5 节刷写文件名一一对应）。

### 4.1 S5M2X（`MC8223X`，官方底包 V2.7 `0x0274`）

```bash
export LUMIX_AES_KEY="<你的S5M2X 32位hex密钥>"
PKG=work/S5m2XV27.bin
EEP=work/S5M2XF.TXT

# 1) 无害探针包（仅首次刷机需要；若此前已刷过 v1.2–v1.4 且保留 policy=1 可跳过，ver 0x0280 -> SD卡命名 S5M2XV28.BIN）
python tools/pack_full_upd.py build \
  --pkg "$PKG" --eep-fix-txt "$EEP" --policy 1 --version 0x0280 \
  --out work/S5M2X_full_0280_probe_policy1.upd

# 2) 主力模型包（v1.5.0 V2.18 S4Deep Dual-View Balanced，hm_d_nw_2nd，ver 0x0350 -> SD卡命名 S5M2XV35.BIN）
#    注：如需刷极净零高门误检档，将 --nb 换为 work/v218_s4deep_dualview_clean_timvx_0x10014.nb（若机身当前版本更高则相应调高 --version，如 0x0360 -> S5M2XV36.BIN）
python tools/pack_full_upd.py build \
  --pkg "$PKG" --eep-fix-txt "$EEP" --policy 1 --version 0x0350 \
  --slot hm_d_nw_2nd \
  --nb work/v218_s4deep_dualview_balanced_timvx_0x10014.nb \
  --allow-over-pool \
  --out work/S5M2X_full_0350_2nd_v150_s4deep_dualview_balanced.upd

# 3) 原厂模型回滚包（保留 policy=1，方便后续继续换模型，ver 0x0390 -> SD卡命名 S5M2XV39.BIN）
python tools/pack_full_upd.py build \
  --pkg "$PKG" --eep-fix-txt "$EEP" --policy 1 --version 0x0390 \
  --out work/S5M2X_full_0390_rollback_stock_policy1.upd

# 4) 100% 恢复出厂包（原厂模型 + policy=0，ver 0x0400 -> SD卡命名 S5M2XV40.BIN）
python tools/pack_full_upd.py build \
  --pkg "$PKG" --eep-fix-txt "$EEP" --policy 0 --version 0x0400 \
  --out work/S5M2X_full_0400_rollback_factory_policy0.upd

# 独立复查生成的模型包（默认读取 LUMIX_AES_KEY，完整验证模板完整性、58 条记录 diff、CRC32、解密回环与 VPMN 容器；无密钥仅做密文差分需显式加 --allow-no-key）
python tools/pack_full_upd.py check work/S5M2X_full_0350_2nd_v150_s4deep_dualview_balanced.upd --pkg "$PKG"
```

### 4.2 S5M2（`MC8223`，官方底包 V3.7 `0x0374`）

```bash
export LUMIX_AES_KEY="<你的S5M2 32位hex密钥>"
PKG=work/S5m2_V37.bin
EEP=work/S5M2F.TXT

# 1) 无害探针包（不改任何模型，ver 0x0380 -> SD卡命名 S5M2_V38.BIN）
python tools/pack_full_upd.py build \
  --pkg "$PKG" --eep-fix-txt "$EEP" --policy 1 --version 0x0380 \
  --out work/S5M2_full_0380_probe_policy1.upd

# 2) 主力模型包（v1.5.0 V2.18 S4Deep Dual-View Balanced，hm_d_nw_2nd，ver 0x0410 -> SD卡命名 S5M2_V41.BIN，高于 v1.4.0 的 0x0400）
python tools/pack_full_upd.py build \
  --pkg "$PKG" --eep-fix-txt "$EEP" --policy 1 --version 0x0410 \
  --slot hm_d_nw_2nd \
  --nb work/v218_s4deep_dualview_balanced_timvx_0x10014.nb \
  --allow-over-pool \
  --out work/S5M2_full_0410_2nd_v150_s4deep_dualview_balanced.upd

# 3) 原厂模型回滚包（保留 policy=1，ver 0x0420 -> SD卡命名 S5M2_V42.BIN）
python tools/pack_full_upd.py build \
  --pkg "$PKG" --eep-fix-txt "$EEP" --policy 1 --version 0x0420 \
  --out work/S5M2_full_0420_rollback_stock_policy1.upd

# 4) 100% 恢复出厂包（原厂模型 + policy=0，ver 0x0430 -> SD卡命名 S5M2_V43.BIN）
python tools/pack_full_upd.py build \
  --pkg "$PKG" --eep-fix-txt "$EEP" --policy 0 --version 0x0430 \
  --out work/S5M2_full_0430_rollback_factory_policy0.upd

# 独立复查生成的模型包（依赖已导出的 LUMIX_AES_KEY 完成解密与 VPMN 审计）
python tools/pack_full_upd.py check work/S5M2_full_0410_2nd_v150_s4deep_dualview_balanced.upd --pkg "$PKG"
```

> 命名说明：exFAT / FAT32 文件系统不区分大小写，`S5M2_V40.BIN` 与 `S5m2_V40.bin`、`S5M2XV34.BIN` 与 `S5m2XV34.bin` 在机内完全等价。为避免混淆，本文统一使用全大写 `.BIN` 并与 `--version` 高 12 位版本号一一对应。

---

## 5. 步骤 4：上机刷写（先探针，再模型）

| 阶段 | S5M2X（V2.7 底包）输入包 → SD 卡文件名 | S5M2（V3.7 底包）输入包 → SD 卡文件名 |
| --- | --- | --- |
| 1. 探针包（仅首次） | `S5M2X_full_0280_probe_policy1.upd` → **`S5M2XV28.BIN`**（`0x0280`） | `S5M2_full_0380_probe_policy1.upd` → **`S5M2_V38.BIN`**（`0x0380`） |
| 2. 主力模型 `v1.5.0` | `S5M2X_full_0350_2nd_v150_s4deep_dualview_balanced.upd` → **`S5M2XV35.BIN`**（`0x0350`） | `S5M2_full_0410_2nd_v150_s4deep_dualview_balanced.upd` → **`S5M2_V41.BIN`**（`0x0410`） |
| 3. 回滚原厂 (`policy=1`) | `S5M2X_full_0390_rollback_stock_policy1.upd` → **`S5M2XV39.BIN`**（`0x0390`） | `S5M2_full_0420_rollback_stock_policy1.upd` → **`S5M2_V42.BIN`**（`0x0420`） |

1. **机内格式化**：将 SD 卡插回卡槽 1，正常开机执行 **`MENU → 设置 → 卡格式化 → 卡槽 1`**。
2. **先刷探针包（若已刷过 `v1.2–v1.4` 且保持 `policy=1` 可直接跳至第 3 步）**：
   - 拔卡插电脑，将探针包拷至 SD 卡根目录并按上表重命名（S5M2X 用 **`S5M2XV28.BIN`**，S5M2 用 **`S5M2_V38.BIN`**）；
   - 核对文件大小精确为 `179,207,168 B` 且 SHA-256 吻合，安全弹出；
   - 插回卡槽 1，开机进 **`MENU → 设置 → 版本显示 → 固件更新`**，确认弹窗后等待进度条走完自动重启。
3. **刷入 `v1.5.0` 模型包**：
   - 拔卡插电脑，**确保根目录没有其他 `.BIN` 文件**，拷入目标模型包并按上表重命名（S5M2X 主力包用 **`S5M2XV35.BIN`**，S5M2 主力包用 **`S5M2_V41.BIN`**）；
   - 核对 `179,207,168 B` + SHA-256，安全弹出；
   - 插回卡槽 1，直接走 **`MENU → 设置 → 版本显示 → 固件更新`**（无需重进服务模式），等待进度条走完自动重启即完成刷写。
4. **版本号显示与实机测试边界说明**：
   - **菜单版本显示不变属正常**：`MENU → 版本显示` 读取的是 `compress_pr` 代码中的硬编码版本（本项目保持 `compress_pr` 原厂不动），刷完后仍显示 `Ver. 2.7`（S5M2X）或 `Ver. 3.7`（S5M2）；但 `pack_full_upd.py` 会把 `--version` 同步写入 `eep_fix +0x181E2/+0x181E4`，用 `ROM BACKUP` 导出 F 区即可核对版本戳已更新（如 `0x0340` / `0x0400`）。
   - **区分“测试卡原图模型表现”与“相机拍屏输入表现”**：
     - [images/verify_on_camera.jpg](../images/verify_on_camera.jpg) 在 Vivante 6.4.11 原生 NV12 仿真器中使用的是**无边框纯原图输入**；
     - 用真机对着显示器/手机拍屏时，输入画面实际混入了**相机 UI / 屏幕边框、背光抬灰、环境反光、摩尔纹和伽马偏色**，暗光与斜拍子图的对比度显著下降，容易漏框。**切勿把拍屏出框数作为模型通过/失败的唯一依据**。
     - **正确验证方式**：开启 `AF-C` + `[检测被摄体]=人物`，在真实环境拍摄真人（弱光、大光圈故意失焦、真人背影/后脑勺、低头/侧身移动、以及杂乱背景空镜观察误框情况），以真实光学成像表现为准。
   - 确认正常后即可删除 SD 卡根目录的刷机文件。

---

## 6. 回滚与版本切换注意事项

- **版本门下限不会抬高（不会挡住未来官方更新）**：实机已证实，因为 `compress_pr` 保持原厂未动，安装自制 NPU 包后机身版本门下限仍维持原厂 `0x0274`（S5M2X）或 `0x0374`（S5M2），**不会阻止日后安装松下官方高版本更新**；同版本号（高于原厂版本）的回滚包或对照包也可直接重复刷写。
- **恢复 100% 出厂状态**：打包并刷入 `--policy 0` 的原厂模型包（S5M2X 用 `0x0400 / S5M2XV40.BIN`，S5M2 用 `0x0430 / S5M2_V43.BIN`），相机即恢复为原厂模型 + 开启 ECDSA 验签的出厂态（之后若想再刷自研模型需重新走步骤 2 开启 `policy=1`）。

---

## 7. 常见菜单报错速查

| 机身提示 | 常见原因 | 解决方法 |
|---|---|---|
| `未找到固件更新文件。`（`0x240`） | ① SD 卡未在机内格式化或根目录有残留文件；② 文件名不符合 `S5M2XV??.BIN`（S5M2X）或 `S5M2_V??.BIN`（S5M2）；③ 误用部分包 | **先机内格式化卡槽 1**，仅拷贝单个 58 组件全量 `.BIN` |
| `存储卡上的固件版本已安装。`（`0x247`） | 包的高 12 位版本号与机身当前版本一致 | 重新打包调高 `--version`（如 `+0x0010`） |
| `存储卡上的固件版本是旧版本。`（`0x248`） | 包的高 12 位版本号低于机身当前版本 | 重新打包调高 `--version`（回滚包同样需版本号更高） |
| 校验失败 / `pack_full_upd.py` 报错 `REFUSED` | ① `LUMIX_AES_KEY` 错误或跨机型混用；② F 区备份存在预期外差异；③ `.nb` 未过 VPMN 校验 | 检查密钥、底包机型与 F 区备份，切勿绕过审计强刷 |
