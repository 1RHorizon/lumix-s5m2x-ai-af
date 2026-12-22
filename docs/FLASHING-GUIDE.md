# S5M2X V2.7 / S5M2 V3.7 自定义 AI 模型刷写与回滚完整手册

> 适用机身：**Panasonic LUMIX DC-S5M2X (`MC8223X`) V2.7 (`0x0274`)** 与 **DC-S5M2 (`MC8223`) V3.7 (`0x0374`)**  
> 真机实测验证：S5M2X（`0x0280 / 0x0300`）与 S5M2（`0x0380 / 0x0390`，社区 Issue #1）均已实刷跑通，`policy=1` 跨包持久保留，`pool=762,880 B` NPU 运行稳定。  
> 合规声明：本文档不含固件二进制、AES 密钥、相机序列号或 EEPROM 备份。

---

## 0. 刷前必读：核心原理与实机避坑要点

1. **必须用 58 组件白名单全量包（`179,207,168 B`）**：
   - S5M2X 菜单升级器（`MENU → 设置 → 版本显示 → 固件更新`）**拒收 `n=1` 部分包**（会报 `未找到固件更新文件`），要求精确 58 组件完整包与**高 12 位版本号递增**（如 `0x0274 → 0x0280 → 0x0300`）。
   - [tools/pack_full_upd.py](../tools/pack_full_upd.py) 硬性锁死白名单：**仅修改 `eep_fix`（来自本机 `S5M2XF.TXT`）与至多 1 个 NPU 模型槽（`hm_d_nw_*`）**；其余 56–57 个官方组件（包括 `loader1`、`program`、`compress_pr`、`eep_adj`、`kizu_data`、`vkizu_data`、`usbcharge`）**逐字节原样拷贝官方 `S5m2XV27.bin` 的原始密文、IV、logical 与 SHA-256**，并在落盘前强制过 7 项硬审计（任一项不通过直接拒绝写入）。
2. **SD 卡务必在相机内格式化**：
   - 即使文件名和包头全部正确，在电脑上格式化的 SD 卡或含杂文件的根目录也常导致菜单瞬间弹出 **`未找到固件更新文件。`**（对话框 `0x240`）。
   - **实机验证解法**：先在机身执行 **`MENU → 设置 → 卡格式化 → 卡槽 1`**（exFAT，128 KB 簇，卷标 `LUMIX`），插电脑后根目录**只放目标那一个 `S5M2XV??.BIN`**，安全弹出后再插回卡槽 1。
3. **`policy=1` 持久化**：
   - 首次通过服务模式把 `eep_fix+0x1801A` 设为 `0x0001` 后，全量包里嵌入本机 `eep_fix`（带 `--policy 1`，且自动保留真机 `+0x1C042='M'`），刷完后 `policy=1` 保持开启——**后续换模型或回滚原厂模型都直接走菜单升级，无需再进服务模式**。
4. **刷写纪律**：
   - 电池电量充足（建议 ≥ 80%）；
   - 拔掉 USB 线、只插 **卡槽 1**；
   - 拷贝完务必在电脑端核对文件大小精确等于 **`179,207,168 B`** 与 SHA-256 一致，再**安全弹出** SD 卡；
   - 升级条走动期间**严禁断电或触碰电源开关**。

---

## 1. 准备工作清单

开始前请确认手头已齐备以下 4 样本地文件（均放进 `.gitignore` 屏蔽的 `work/` 目录）：

1. 官方 `S5m2XV27.bin`（`179,207,168 B`，来自松下官网 V2.7 更新包）；
2. 从本机提取的 **32 位十六进制 AES-128 密钥**（参考上游 `lumix-s5m2x-research` 的 `blindkey` 只读工具，仅走环境变量 `LUMIX_AES_KEY`，绝不写入文件）；
3. 本机导出的 5 区 EEPROM 备份（其中 `S5M2XF.TXT` 用于打包）；
4. 从本仓库 Releases 下载并通过校验的 `.nb` 文件：
   ```bash
   python tools/verify_vpmn.py work/v216_stock_rot14_normal_fp003_nofold_timvx_0x10014.nb
   ```
   确认输出包含 `PASS`，且 `version=0x00010014`、`hw_target=0x84`、`feat_db=0x23`、`SH=3`、`empty=0`。

---

## 2. 步骤 1：EEPROM 五区双备份（必做）

1. 拔掉 USB 线，关闭相机。
2. 插入 SD 卡（卡槽 1），按住 **`PLAY`（机身左下回放三角键）+ `AF-ON`** 不放，同时打开电源开关，进入服务模式。
3. 在菜单选择 `ROM BACKUP → DSC→SD`，导出 `S5M2XU.TXT`、`S5M2XA.TXT`、`S5M2XF.TXT`、`S5M2XK.TXT`、`S5M2XX.TXT` 五个文件。
4. 建议连续导出两遍，拷贝到电脑核对两遍的 SHA-256 完全一致，并在电脑/云盘以外做好**异地双备份**（这是你机身的唯一校准与恢复底牌）。

---

## 3. 步骤 2：首次开启 `policy = 1`（跳过外层 ECDSA 验签）

1. 复制一份 `S5M2XF.TXT`（保留原版不动）。
2. 打开副本，找到 **`Hc00`** 这一行（对应 `eep_fix + 0x18000`），将第 14 个 16 进制字（从 `L0` 数起的 **`Ld`** 列，即 `eep_fix + 0x1801A`）从 **`0000`** 改为 **`0001`**。
3. 核对 diff 确认整份文件**仅改动该 1 个字节**，拷回 SD 卡根目录。
4. 进服务模式执行 `ROM BACKUP → SDALL→DSC(FORCE)` 写回，再重新导出一次 `S5M2XF.TXT` 核对写入成功且无多余字节变动。

---

## 4. 步骤 3：本地构建探针包、模型包与回滚包

```bash
export LUMIX_AES_KEY="<你的32位hex密钥>"
PKG=work/S5m2XV27.bin
EEP=work/S5M2XF.TXT

# 1) 无害探针包（不改任何模型，ver 0x0280 -> S5M2XV28.BIN）
python tools/pack_full_upd.py build \
  --pkg "$PKG" --eep-fix-txt "$EEP" --policy 1 --version 0x0280 \
  --out work/S5M2X_full_0280_probe_policy1.upd

# 2) 旗舰模型包（V2.16-rot14 normal v1.2.0，hm_d_nw_2nd，pool=762 KB，ver 0x0310 -> S5M2XV31.BIN）
python tools/pack_full_upd.py build \
  --pkg "$PKG" --eep-fix-txt "$EEP" --policy 1 --version 0x0310 \
  --slot hm_d_nw_2nd \
  --nb work/v216_stock_rot14_normal_fp003_nofold_timvx_0x10014.nb \
  --allow-over-pool \
  --out work/S5M2X_full_0310_2nd_v216_normal_fp003.upd

# 3) 高灵敏度备选（V2.16-rot14 normal 高敏档 v1.2.0，可选，ver 0x0320 -> S5M2XV32.BIN）
python tools/pack_full_upd.py build \
  --pkg "$PKG" --eep-fix-txt "$EEP" --policy 1 --version 0x0320 \
  --slot hm_d_nw_2nd \
  --nb work/v216_stock_rot14_normal_cal_nofold_timvx_0x10014.nb \
  --allow-over-pool \
  --out work/S5M2X_full_0320_2nd_v216_normal_cal.upd

# 4) 保守小 pool 备选（可选，pool=615 KB < stock，无需 --allow-over-pool，ver 0x0320 -> S5M2XV32.BIN）
python tools/pack_full_upd.py build \
  --pkg "$PKG" --eep-fix-txt "$EEP" --policy 1 --version 0x0320 \
  --slot hm_d_nw_2nd \
  --nb work/v213_c96_fwqat_ma_cal_timvx_0x10014.nb \
  --out work/S5M2X_full_0320_2nd_v213_c96_cal.upd

# 5) 原厂模型回滚包（保留 policy=1，方便以后继续换模型，ver 0x0390 -> S5M2XV39.BIN）
python tools/pack_full_upd.py build \
  --pkg "$PKG" --eep-fix-txt "$EEP" --policy 1 --version 0x0390 \
  --out work/S5M2X_full_0390_rollback_stock_policy1.upd

# 6) 100% 恢复出厂包（原厂模型 + policy=0，ver 0x0400 -> S5M2XV40.BIN）
python tools/pack_full_upd.py build \
  --pkg "$PKG" --eep-fix-txt "$EEP" --policy 0 --version 0x0400 \
  --out work/S5M2X_full_0400_rollback_factory_policy0.upd
```

任何时候都可以用下面命令独立复查生成的包（验证 58 条记录 diff、CRC32、解密回环与 VPMN 容器）：

```bash
python tools/pack_full_upd.py check work/S5M2X_full_0310_2nd_v216_normal_fp003.upd --pkg "$PKG"
```

---

## 5. 步骤 4：上机刷写（先探针，再模型）

1. **机内格式化**：将 SD 卡插回卡槽 1，正常开机执行 **`MENU → 设置 → 卡格式化 → 卡槽 1`**。
2. **刷探针包（`0x0280` / S5M2 用 `0x0380`）**：
   - 拔卡插电脑，拷贝探针包到 SD 卡根目录并重命名为 **`S5M2XV28.BIN`**（S5M2 命名 **`S5m2_V38.bin`**）；
   - 核对文件大小为 `179,207,168 B` 且 SHA-256 吻合，安全弹出；
   - 插回卡槽 1，开机进 **`MENU → 设置 → 版本显示 → 固件更新`**，确认弹窗后等待进度条走完自动重启。
3. **刷旗舰模型包（`0x0300` / S5M2 用 `0x0390`）**：
   - 拔卡插电脑，**删除探针包**，拷贝模型包到根目录并重命名为 **`S5M2XV30.BIN`**（S5M2 命名 **`S5m2_V39.bin`**）；
   - 核对 `179,207,168 B` + SHA-256，安全弹出；
   - 插回卡槽 1，直接走 **`MENU → 设置 → 版本显示 → 固件更新`**（无需重进服务模式），等待进度条走完自动重启即完成刷写。
4. **关于版本号显示与量化验证**：
   - **菜单版本显示不变属正常**：`MENU → 版本显示` 读取的是 `compress_pr` 代码中的硬编码版本（本项目保持 `compress_pr` 原厂不动），刷完后仍显示 `Ver. 2.7`（S5M2X）或 `Ver. 3.7`（S5M2）；但 `pack_full_upd.py` 会把 `--version` 同步写入 `eep_fix +0x181E2/+0x181E4`，用 `ROM BACKUP` 导出 F 区即可看到该版本戳已更新。
   - **量化验证模型生效（10 秒实机拍屏测试卡）**：在电脑或手机全屏打开 **[images/verify_on_camera.jpg](../images/verify_on_camera.jpg)**，机身开启 `[检测被摄体] = 人物`，对准整张测试卡或逐格放大（1–4 格分别为 `+45° 斜拍`、`-45° 斜拍`、`重度虚焦`、`极暗夜景`）：**原厂 `51_hm_d_nw_2nd` 在整张与单格下均为 `0/4` 不出框，刷入自研 `V2.16` / `V2.14` 后均为 `4/4` 稳出人头白框**。也可刷回原厂模型包做同屏 A/B 对比。
   - 确认正常后即可删除 SD 卡根目录的刷机文件。

---

## 6. 回滚与版本切换注意事项

- **版本门下限不会抬高（不会挡住未来官方更新）**：实机已证实，因为 `compress_pr` 保持原厂未动，安装自制 NPU 包后机身版本门下限仍维持原厂 `0x0274`（S5M2X）或 `0x0374`（S5M2），**不会阻止日后安装松下官方高版本更新**；同版本号（高于原厂版本）的回滚包或对照包也可直接重复刷写。
- **恢复 100% 出厂状态**：打包并刷入 `--policy 0` 的原厂模型包（如 `0x0400`），相机即恢复为原厂模型 + 开启 ECDSA 验签的出厂态（之后若想再刷自研模型需重新走步骤 2 开启 `policy=1`）。

---

## 7. 常见菜单报错速查

| 机身提示 | 常见原因 | 解决方法 |
|---|---|---|
| `未找到固件更新文件。`（`0x240`） | ① SD 卡未在机内格式化或根目录有残留文件；② 文件名不符合 `S5M2XV??.BIN`；③ 误用部分包 | **先机内格式化卡槽 1**，仅拷贝单个 58 组件全量 `S5M2XV??.BIN` |
| `存储卡上的固件版本已安装。`（`0x247`） | 包的高 12 位版本号与机身当前版本一致 | 重新打包调高 `--version`（如 `+0x0010`） |
| `存储卡上的固件版本是旧版本。`（`0x248`） | 包的高 12 位版本号低于机身当前版本 | 重新打包调高 `--version`（回滚包同样需版本号更高） |
| 校验失败 / `pack_full_upd.py` 报错 `REFUSED` | ① `LUMIX_AES_KEY` 错误；② `S5M2XF.TXT` 存在预期外差异；③ `.nb` 未过 VPMN 校验 | 检查密钥与 `S5M2XF.TXT` 备份，切勿绕过审计强刷 |
