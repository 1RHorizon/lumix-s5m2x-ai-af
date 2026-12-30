#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pack_partial_upd.py -- Build and audit n=1 partial LUMIX UPD packages for S5M2X V2.7 / S5M2 V3.7.

Safety boundaries (hard-enforced):
  * Allowlist-only single-component (n=1) partial UPD packages:
      - probe    : lens_hist / history (flags=2 plaintext, no AES key required)
      - model    : hm_d_nw_1st .. hm_d_nw_7th (flags=3 encrypted, 0x160000 B slot)
      - rollback : hm_d_nw_1st .. hm_d_nw_7th verbatim stock ciphertext from official UPD
  * Refuses boot-critical components (loader1, program, compress_pr, eep_*) and 58-entry full packs.
  * Never hardcodes or prints the AES key (pass via --key-hex, --key-file, or LUMIX_AES_KEY).
  * Automatically runs VPMN container validation before packing and 6-point installability audit after.
"""
import argparse
import hashlib
import os
import struct
import sys
import tempfile
import zlib
from pathlib import Path

_THIS = Path(__file__).resolve().parent
if str(_THIS) not in sys.path:
    sys.path.insert(0, str(_THIS))

import lumix_aes5  # noqa: E402
import upd_format  # noqa: E402

SLOT_SIZE = 0x160000          # 1,441,792 B fixed NPU slot size
STOCK_2ND_POOL = 677_376      # stock 2nd/5th pool.size soft limit
MIN_SLOT_MARGIN = 20 * 1024   # rule (a): >= 20 KB margin
EXPECTED_MODELS = ("MC8223", "MC8223X")

SAFE_PROBE_SLOTS = ("lens_hist", "history")
SAFE_MODEL_SLOTS = (
    "hm_d_nw_1st",
    "hm_d_nw_2nd",
    "hm_d_nw_3rd",
    "hm_d_nw_4th",
    "hm_d_nw_5th",
    "hm_d_nw_6th",
    "hm_d_nw_7th",
)
SLOT_EXPECTED_OUT_CH = {
    "hm_d_nw_1st": 9,
    "hm_d_nw_2nd": 7,
    "hm_d_nw_3rd": 7,
    "hm_d_nw_4th": 8,
    "hm_d_nw_5th": 7,
    "hm_d_nw_6th": 7,
    "hm_d_nw_7th": 7,
}

VPMN_SEC_NAMES = (
    "input_table", "output_table", "layer_table", "operation_table",
    "LCD_table", "LCD", "nn_op_data", "tp_op_data",
    "sh_op_data", "patch_data", "layer_param", "sw_op_data",
    "hw_init_op", "ICD_table", "ICD", "ppu_param",
)


def parse_version(val):
    """Parse version like '0x0275', '0275', or '2.7.5' into u16."""
    s = str(val).strip()
    if "." in s:
        parts = [int(p) for p in s.split(".")]
        if len(parts) != 3 or not (0 <= parts[0] <= 255 and 0 <= parts[1] <= 15 and 0 <= parts[2] <= 15):
            raise ValueError(f"invalid dotted version: {val!r}")
        return (parts[0] << 8) | (parts[1] << 4) | parts[2]
    v = int(s, 16)
    if not (0 <= v <= 0xFFFF):
        raise ValueError(f"version out of u16 range (0x0000..0xFFFF): {val!r}")
    return v


def fmt_version(v):
    return f"0x{v:04X} ({(v >> 8) & 0xFF}.{(v >> 4) & 0xF}.{v & 0xF})"


def atomic_write_bytes(out_path, data):
    """Atomically write bytes to out_path via a sibling temporary file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_bytes(data)
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def refuse_same_path(out_path, pkg_path):
    """Refuse to overwrite the official template package in place."""
    if Path(out_path).resolve() == Path(pkg_path).resolve():
        raise SystemExit(f"REFUSED: --out ({out_path}) must not overwrite template --pkg ({pkg_path})")


def resolve_key(key_hex=None, key_file=None, required=True):
    """Load 16-byte AES key without ever printing it. Priority: --key-hex > --key-file > LUMIX_AES_KEY."""
    if key_hex:
        s = key_hex.strip()
        if len(s) != 32:
            raise ValueError("AES key must be exactly 32 hex characters (16 bytes)")
        return bytes.fromhex(s)
    if key_file:
        p = Path(key_file)
        text = p.read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("key="):
                s = line[4:].strip()
                if len(s) == 32:
                    return bytes.fromhex(s)
        stripped = text.strip()
        if len(stripped) == 32:
            return bytes.fromhex(stripped)
        raise ValueError(f"no 32-hex-char key found in {p}")
    env_hex = os.environ.get("LUMIX_AES_KEY")
    if env_hex:
        s = env_hex.strip()
        if len(s) != 32:
            raise ValueError("LUMIX_AES_KEY must be exactly 32 hex characters (16 bytes)")
        return bytes.fromhex(s)
    if required:
        raise ValueError("AES key required for flags=3 encryption: pass --key-hex, --key-file, or LUMIX_AES_KEY")
    return None


def validate_vpmn_bytes(
    data,
    slot="hm_d_nw_2nd",
    allow_tight_margin=False,
    allow_over_pool=False,
    allow_0x1000e=False,
):
    """Validate a raw .nb or 0xFF-padded 0x160000 slot buffer against S5M2X V2.7 hard contracts."""
    errors = []
    warnings = []
    size = len(data)
    if size < 0x200:
        return {
            "ok": False,
            "errors": [f"file too small ({size} B, minimum VPMN header is 512 B)"],
            "warnings": [],
            "size": size,
            "sec_end": 0,
            "margin": SLOT_SIZE,
            "version": 0,
            "hw_target": 0,
            "feat_db": 0,
            "net_name": "",
            "pool_size": 0,
            "vip_size": 0,
            "layers": 0,
            "ops": 0,
            "sh": 0,
            "nn": 0,
            "tp": 0,
            "empty_ops": 0,
            "layer0": "",
            "inputs": [],
            "outputs": [],
        }

    magic = data[0:4]
    version, hw_target = struct.unpack_from("<II", data, 4)
    net_name = data[0x0C:0x4C].split(b"\x00", 1)[0].decode("ascii", errors="replace")
    layer_cnt, op_cnt, in_cnt, out_cnt, feat_db = struct.unpack_from("<5I", data, 0x4C)
    pool_size, _pool_align, _pool_base = struct.unpack_from("<3I", data, 0x15C)
    _axi_base, _axi_size, _vip_base, vip_size = struct.unpack_from("<4I", data, 0x168)

    secs = {}
    for i, name in enumerate(VPMN_SEC_NAMES):
        off, sz = struct.unpack_from("<II", data, 0x178 + i * 8)
        secs[name] = (off, sz)

    if magic != b"VPMN":
        errors.append(f"bad magic {magic!r} (expected b'VPMN')")
    if version == 0x00010014:
        pass
    elif version == 0x0001000E:
        if not allow_0x1000e:
            errors.append(f"version 0x{version:08X} != primary 0x00010014 (pass --allow-0x1000e for fallback)")
    else:
        errors.append(f"unsupported VPMN version 0x{version:08X} (expected 0x00010014 or 0x0001000E)")
    if hw_target != 0x84:
        errors.append(f"hw_target 0x{hw_target:02X} != 0x84")
    if version == 0x00010014 and feat_db != 0x23:
        errors.append(f"feat_db 0x{feat_db:X} != 0x23")
    if size > SLOT_SIZE:
        errors.append(f"size {size:,} B exceeds slot limit {SLOT_SIZE:,} B")

    # Compute unpadded effective content end from section table
    sec_end = max((o + s for o, s in secs.values()), default=0)
    if sec_end > size:
        oob = [k for k, (o, s) in secs.items() if o + s > size]
        errors.append(f"section bounds OOB: {oob}")

    margin = SLOT_SIZE - sec_end
    if margin < MIN_SLOT_MARGIN:
        msg = f"slot margin {margin:,} B < {MIN_SLOT_MARGIN:,} B (effective content {sec_end:,} B)"
        if allow_tight_margin:
            warnings.append(msg)
        else:
            errors.append(msg + " (pass --allow-tight-margin to override)")

    if pool_size > STOCK_2ND_POOL:
        msg = f"pool.size {pool_size:,} B > stock 2nd/5th {STOCK_2ND_POOL:,} B"
        if allow_over_pool:
            warnings.append(msg)
        else:
            errors.append(msg + " (pass --allow-over-pool to override)")

    if vip_size != 131_072:
        warnings.append(f"vip_sram.size={vip_size:,} (stock=131,072)")

    # Validate I/O tensors
    def _read_io(off, cnt):
        items = []
        for idx in range(cnt):
            p = off + idx * 116
            if p + 116 > size:
                errors.append(f"IO table OOB at index {idx}")
                break
            dim_cnt = struct.unpack_from("<I", data, p)[0]
            dims = list(struct.unpack_from("<6I", data, p + 4)[:dim_cnt])
            dfmt, dtype, qfmt, _fpos, scale, zp = struct.unpack_from("<3Iifi", data, p + 0x1C)
            items.append(dict(dims=dims, dfmt=dfmt, dtype=dtype, qfmt=qfmt, scale=scale, zp=zp))
        return items

    inputs = _read_io(secs["input_table"][0], in_cnt)
    outputs = _read_io(secs["output_table"][0], out_cnt)

    if in_cnt != 2:
        errors.append(f"inputs={in_cnt} (expected 2 NV12 planes)")
    elif len(inputs) == 2:
        if inputs[0]["dims"][:2] != [320, 256] or inputs[1]["dims"][:2] != [320, 128]:
            errors.append(f"unexpected NV12 input dims: {[x['dims'] for x in inputs]}")

    exp_ch = SLOT_EXPECTED_OUT_CH.get(slot, 7)
    if out_cnt != 1:
        errors.append(f"outputs={out_cnt} (expected 1)")
    elif len(outputs) == 1:
        od = outputs[0]["dims"]
        if od[:2] != [exp_ch, 1680]:
            errors.append(f"output dims {od} != expected [{exp_ch}, 1680, 1] for {slot}")
        if outputs[0]["qfmt"] != 2:
            errors.append(f"output quant format {outputs[0]['qfmt']} != 2 (AFFINE_ASYMMETRIC)")

    # Validate layer[0] NV12 preprocess and op table (SH/NN/TP, zero empty ops)
    l_off, _l_sz = secs["layer_table"]
    layer0_name = ""
    if layer_cnt == 0 or l_off + 76 > size:
        errors.append(f"invalid layer_table (layer_cnt={layer_cnt}, off=0x{l_off:X})")
    else:
        layer0_name = data[l_off:l_off + 64].split(b"\x00", 1)[0].decode("ascii", errors="replace")
        if "nv12" not in layer0_name.lower():
            errors.append(f"layer[0]={layer0_name!r} does not look like NV12 preprocess")

    o_off, o_sz = secs["operation_table"]
    n_sh = n_nn = n_tp = empty_ops = 0
    ent = o_sz // op_cnt if op_cnt else 0
    if ent and o_sz == ent * op_cnt and o_off + o_sz <= size:
        types = [struct.unpack_from("<I", data, o_off + i * ent)[0] for i in range(op_cnt)]
        empty_ops = sum(1 for i in range(op_cnt) if not any(data[o_off + i * ent:o_off + (i + 1) * ent]))
        n_sh, n_nn, n_tp = types.count(1), types.count(2), types.count(3)
        if empty_ops > 0:
            errors.append(f"empty op entries={empty_ops} (TIM-VX RunGraph missing?)")
        if n_sh == 0:
            errors.append("SH shader ops=0 (NV12 preproc / resize missing)")
    else:
        errors.append(f"malformed operation_table (size={o_sz}, op_cnt={op_cnt})")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "size": size,
        "sec_end": sec_end,
        "margin": margin,
        "version": version,
        "hw_target": hw_target,
        "feat_db": feat_db,
        "net_name": net_name,
        "pool_size": pool_size,
        "vip_size": vip_size,
        "layers": layer_cnt,
        "ops": op_cnt,
        "sh": n_sh,
        "nn": n_nn,
        "tp": n_tp,
        "empty_ops": empty_ops,
        "layer0": layer0_name,
        "inputs": inputs,
        "outputs": outputs,
    }


def pad_nb_to_slot(nb_bytes):
    """Pad raw .nb with 0xFF to exact 0x160000 bytes."""
    if len(nb_bytes) > SLOT_SIZE:
        raise ValueError(f".nb size {len(nb_bytes):,} exceeds slot size {SLOT_SIZE:,}")
    if len(nb_bytes) == SLOT_SIZE:
        return nb_bytes
    return nb_bytes + (b"\xFF" * (SLOT_SIZE - len(nb_bytes)))


def find_record(upd, name):
    matches = [r for r in upd.records if r.name == name]
    if not matches:
        raise ValueError(f"component {name!r} not found in template UPD")
    if len(matches) > 1:
        raise ValueError(f"multiple records named {name!r} in template UPD")
    return matches[0]


def check_upd(pkg_bytes, key=None, base_version=None, check_vpmn=True, require_key=False):
    """Run the 6-point installability audit (Report 141 §6.5 & Report 63 §1.5)."""
    u = upd_format.Upd(pkg_bytes)
    checks = []

    # 1. panasonic marker @0x200
    marker_ok = pkg_bytes[0x200:0x20A] == b"panasonic\x00" and pkg_bytes[0x20A:0x220] == b"\x00" * 22
    checks.append(("panasonic marker @0x200", marker_ok, "exact" if marker_ok else repr(pkg_bytes[0x200:0x210])))

    # 2. Four version copies match (0x1C/0x1E/0x2BC/0x2BE)
    v1 = struct.unpack_from("<H", pkg_bytes, 0x1C)[0]
    v2 = struct.unpack_from("<H", pkg_bytes, 0x1E)[0]
    v3 = struct.unpack_from("<H", pkg_bytes, 0x2BC)[0]
    v4 = struct.unpack_from("<H", pkg_bytes, 0x2BE)[0]
    ver_same = (v1 == v2 == v3 == v4)
    ver_note = fmt_version(v1)
    if base_version is not None and v1 <= base_version:
        ver_note += f" (WARNING: <= template {fmt_version(base_version)})"
    checks.append(("四处版本一致 (0x1C/0x1E/0x2BC/0x2BE)", ver_same, ver_note))

    # 3. Header copy @0x2A0 == header[0:0x40] + safe header fields
    hdr_copy_ok = pkg_bytes[0x2A0:0x2E0] == pkg_bytes[0x00:0x40]
    utype = struct.unpack_from("<I", pkg_bytes, 0x20)[0]
    crc_mode = struct.unpack_from("<I", pkg_bytes, 0x2C)[0]
    enc_mode = struct.unpack_from("<I", pkg_bytes, 0x34)[0]
    hdr_fields_ok = hdr_copy_ok and utype == 0x00010004 and crc_mode == 3 and enc_mode == 3 and u.model in EXPECTED_MODELS
    checks.append((
        "头部副本 @0x2A0 == header[0:0x40] 且关键头字段正常",
        hdr_fields_ok,
        f"model={u.model} u_type=0x{utype:08X} crc_mode={crc_mode} enc_mode={enc_mode}",
    ))

    # 4. Outer CRC32 @0x40
    calc_crc = zlib.crc32(pkg_bytes[upd_format.HEADER:]) & 0xFFFFFFFF
    crc_ok = (u.crc == calc_crc)
    checks.append(("CRC32@0x40 正确", crc_ok, f"0x{u.crc:08X}"))

    # 5. Data span / offset / count / 0x200 alignment consistency
    first_off, payload_sz, count = struct.unpack_from("<III", pkg_bytes, upd_format.FIRSTOFF_OFF)
    exp_first = upd_format._align_up(upd_format.REC_OFF + count * upd_format.REC) - upd_format.HEADER
    sum_sizes = sum(r.size for r in u.records)
    cur = first_off
    offsets_ok = True
    for r in u.records:
        if r.file_offset != cur or (r.size % upd_format.DATA_ALIGN != 0):
            offsets_ok = False
        cur += r.size
    span_ok = (
        count == len(u.records)
        and first_off == exp_first
        and payload_sz == sum_sizes
        and u.span == first_off + payload_sz
        and len(pkg_bytes) == upd_format.HEADER + u.span
        and offsets_ok
    )
    checks.append((
        "数据跨度自洽 (first_off / payload / count / total_span / 0x200)",
        span_ok,
        f"count={count} first_off=0x{first_off:X} payload={payload_sz:,} total={len(pkg_bytes):,}",
    ))

    # 6. Per-component plaintext SHA-256 (+ VPMN check for hm_d_nw_* when decrypted)
    sha_ok = True
    sha_details = []
    vpmn_details = []
    skipped_enc = []
    for r in u.records:
        if r.size == 0:
            continue
        if r.flags == 2:
            pt = u.data(r)
        elif r.flags == 3:
            if key is None:
                skipped_enc.append(r.name)
                sha_details.append(f"{r.name}:flags=3(未提供密钥跳过解密校验)")
                continue
            pt = u.plaintext(r, key, aes=lumix_aes5)
        else:
            sha_ok = False
            sha_details.append(f"{r.name}:unexpected flags={r.flags}")
            continue
        got = hashlib.sha256(pt).digest()
        if got != r.sha256:
            sha_ok = False
            sha_details.append(f"{r.name}:SHA_MISMATCH")
        else:
            sha_details.append(f"{r.name}:OK({got.hex()[:12]}…)")
            if check_vpmn and r.name in SAFE_MODEL_SLOTS:
                vr = validate_vpmn_bytes(
                    pt,
                    slot=r.name,
                    allow_tight_margin=True,
                    allow_over_pool=True,
                    allow_0x1000e=True,
                )
                vpmn_details.append((r.name, vr))
                if not vr["ok"]:
                    sha_ok = False

    if skipped_enc and require_key:
        sha_ok = False
    sha_label = (
        "逐组件明文 SHA-256 正确"
        if not skipped_enc
        else "逐组件明文 SHA-256（未提供密钥，已跳过加密组件解密）"
    )
    checks.append((sha_label, sha_ok, ", ".join(sha_details) or "no records"))

    all_ok = all(ok for _, ok, _ in checks)
    return {
        "ok": all_ok,
        "upd": u,
        "checks": checks,
        "vpmn": vpmn_details,
        "skipped_enc": skipped_enc,
    }


def print_audit(res):
    u = res["upd"]
    print(f"UPD Audit: model={u.model} version={fmt_version(u.version)} records={len(u.records)} size={len(u.raw):,} B")
    for name, ok, detail in res["checks"]:
        tag = "OK" if ok else "FAIL"
        print(f"  [{tag:4s}] {name}: {detail}")
    for r in u.records:
        print(f"    rec[{r.index}] name={r.name:12s} size={r.size:9,d} logical=0x{r.logical:08X} flags={r.flags} sha={r.sha256.hex()[:16]}…")
    for slot, vr in res["vpmn"]:
        tag = "PASS" if vr["ok"] else "FAIL"
        print(
            f"    vpmn[{slot}]: {tag} ver=0x{vr['version']:08X} hw=0x{vr['hw_target']:02X} "
            f"pool={vr['pool_size']:,} content={vr['sec_end']:,} margin={vr['margin']:,} "
            f"ops=SH:{vr['sh']}/NN:{vr['nn']}/TP:{vr['tp']}/empty:{vr['empty_ops']}"
        )
        for e in vr["errors"]:
            print(f"      ERROR: {e}")


def _validate_version_bump(template_upd, target_ver, allow_same_version=False):
    if not allow_same_version and target_ver <= template_upd.version:
        raise ValueError(
            f"target version {fmt_version(target_ver)} must be > template {fmt_version(template_upd.version)} "
            "(camera rejects <= installed version; pass --allow-same-version only for offline tests)"
        )


def cmd_probe(args):
    if args.slot not in SAFE_PROBE_SLOTS:
        raise SystemExit(f"REFUSED: probe slot must be one of {SAFE_PROBE_SLOTS}, got {args.slot!r}")
    refuse_same_path(args.out, args.pkg)
    tpl_bytes = Path(args.pkg).read_bytes()
    tpl = upd_format.Upd(tpl_bytes)
    if not tpl.crc_ok():
        raise SystemExit("REFUSED: official template UPD failed outer CRC32@0x40 check (file corrupted?)")
    ver = parse_version(args.version)
    _validate_version_bump(tpl, ver, args.allow_same_version)

    rec = find_record(tpl, args.slot)
    if rec.flags != 2:
        raise SystemExit(f"REFUSED: {args.slot} has flags={rec.flags}, expected plaintext flags=2")
    raw_blob = tpl.data(rec)
    if hashlib.sha256(raw_blob).digest() != rec.sha256:
        raise SystemExit("template probe component SHA-256 mismatch; official package corrupted?")

    out_bytes = upd_format.Upd.build(
        tpl_bytes,
        records=[{
            "name": rec.name,
            "logical": rec.logical,
            "flags": rec.flags,
            "iv": rec.iv,
            "plaintext": raw_blob,
        }],
        version=ver,
    )
    audit = check_upd(out_bytes, key=None, base_version=tpl.version)
    print_audit(audit)
    if not audit["ok"]:
        raise SystemExit("AUDIT FAILED: refusing to write output")
    out_path = Path(args.out)
    atomic_write_bytes(out_path, out_bytes)
    print(f"WROTE probe partial UPD -> {out_path} ({len(out_bytes):,} B, sha256={hashlib.sha256(out_bytes).hexdigest()})")


def cmd_rollback(args):
    if args.slot not in SAFE_MODEL_SLOTS:
        raise SystemExit(f"REFUSED: rollback slot must be one of {SAFE_MODEL_SLOTS}, got {args.slot!r}")
    refuse_same_path(args.out, args.pkg)
    tpl_bytes = Path(args.pkg).read_bytes()
    tpl = upd_format.Upd(tpl_bytes)
    if not tpl.crc_ok():
        raise SystemExit("REFUSED: official template UPD failed outer CRC32@0x40 check (file corrupted?)")
    ver = parse_version(args.version)
    _validate_version_bump(tpl, ver, args.allow_same_version)

    rec = find_record(tpl, args.slot)
    if rec.flags != 3 or rec.size != SLOT_SIZE:
        raise SystemExit(f"unexpected template record for {args.slot}: flags={rec.flags}, size={rec.size}")
    stock_ct = tpl.data(rec)
    key = resolve_key(args.key_hex, args.key_file, required=False)

    out_bytes = upd_format.Upd.build(
        tpl_bytes,
        records=[{
            "name": rec.name,
            "logical": rec.logical,
            "flags": rec.flags,
            "iv": rec.iv,
            "raw": stock_ct,
            "sha256": rec.sha256,
        }],
        version=ver,
    )
    audit = check_upd(out_bytes, key=key, base_version=tpl.version)
    print_audit(audit)
    if not audit["ok"]:
        raise SystemExit("AUDIT FAILED: refusing to write output")
    out_path = Path(args.out)
    atomic_write_bytes(out_path, out_bytes)
    print(f"WROTE stock rollback partial UPD -> {out_path} ({len(out_bytes):,} B, sha256={hashlib.sha256(out_bytes).hexdigest()})")


def cmd_model(args):
    if args.slot not in SAFE_MODEL_SLOTS:
        raise SystemExit(f"REFUSED: model slot must be one of {SAFE_MODEL_SLOTS}, got {args.slot!r}")
    refuse_same_path(args.out, args.pkg)
    tpl_bytes = Path(args.pkg).read_bytes()
    tpl = upd_format.Upd(tpl_bytes)
    if not tpl.crc_ok():
        raise SystemExit("REFUSED: official template UPD failed outer CRC32@0x40 check (file corrupted?)")
    ver = parse_version(args.version)
    _validate_version_bump(tpl, ver, args.allow_same_version)
    key = resolve_key(args.key_hex, args.key_file, required=True)

    rec = find_record(tpl, args.slot)
    if rec.flags != 3 or rec.size != SLOT_SIZE:
        raise SystemExit(f"unexpected template record for {args.slot}: flags={rec.flags}, size={rec.size}")

    # Verify key against template slot BEFORE encrypting custom model (prevents wrong-key bricking of slot)
    if not args.skip_key_check:
        tpl_pt = tpl.plaintext(rec, key, aes=lumix_aes5)
        if hashlib.sha256(tpl_pt).digest() != rec.sha256:
            raise SystemExit("REFUSED: AES key failed to decrypt official template slot (SHA-256 mismatch)")

    nb_raw = Path(args.nb).read_bytes()
    vr = validate_vpmn_bytes(
        nb_raw,
        slot=args.slot,
        allow_tight_margin=args.allow_tight_margin,
        allow_over_pool=args.allow_over_pool,
        allow_0x1000e=args.allow_0x1000e,
    )
    print(
        f"VPMN Pre-Check [{args.slot}]: {'PASS' if vr['ok'] else 'FAIL'} | "
        f"raw={len(nb_raw):,} B, content={vr['sec_end']:,} B, margin={vr['margin']:,} B, "
        f"pool={vr['pool_size']:,} B, ver=0x{vr['version']:08X}, "
        f"ops=SH:{vr['sh']}/NN:{vr['nn']}/TP:{vr['tp']}/empty:{vr['empty_ops']}"
    )
    for w in vr["warnings"]:
        print(f"  WARN: {w}")
    for e in vr["errors"]:
        print(f"  ERROR: {e}")
    if not vr["ok"]:
        raise SystemExit("REFUSED: VPMN validation failed")

    padded = pad_nb_to_slot(nb_raw)
    out_bytes = upd_format.Upd.build(
        tpl_bytes,
        records=[{
            "name": rec.name,
            "logical": rec.logical,
            "flags": rec.flags,
            "iv": rec.iv,
            "plaintext": padded,
        }],
        key=key,
        aes=lumix_aes5,
        version=ver,
    )

    audit = check_upd(out_bytes, key=key, base_version=tpl.version)
    print_audit(audit)
    if not audit["ok"]:
        raise SystemExit("AUDIT FAILED: refusing to write output")

    # Round-trip decrypt byte-exactness check
    dec_pt = audit["upd"].plaintext(audit["upd"].records[0], key, aes=lumix_aes5)
    if dec_pt != padded:
        raise SystemExit("INTERNAL ERROR: decrypt round-trip != padded .nb")

    out_path = Path(args.out)
    atomic_write_bytes(out_path, out_bytes)
    print(f"WROTE model partial UPD -> {out_path} ({len(out_bytes):,} B, sha256={hashlib.sha256(out_bytes).hexdigest()})")


def cmd_check(args):
    pkg_bytes = Path(args.upd).read_bytes()
    key = resolve_key(args.key_hex, args.key_file, required=False)
    base_ver = None
    if args.pkg:
        base_ver = upd_format.Upd(Path(args.pkg).read_bytes()).version
    audit = check_upd(pkg_bytes, key=key, base_version=base_ver)
    print_audit(audit)
    if not audit["ok"]:
        sys.exit(2)


def cmd_selftest(args):
    tpl_path = Path(args.pkg)
    nb_path = Path(args.nb)
    tpl_bytes = tpl_path.read_bytes()
    tpl = upd_format.Upd(tpl_bytes)
    print(f"=== Selftest against {tpl_path.name} ({fmt_version(tpl.version)}, {len(tpl.records)} recs) ===")

    # 1. Identity rebuild of full official UPD (proves Upd.build is byte-identical)
    id_recs = [
        {
            "name": r.name,
            "logical": r.logical,
            "flags": r.flags,
            "iv": r.iv,
            "raw": tpl.data(r),
            "sha256": r.sha256,
        }
        for r in tpl.records
    ]
    rebuilt = upd_format.Upd.build(tpl_bytes, id_recs)
    assert rebuilt == tpl_bytes, "identity rebuild mismatch!"
    print(f"[PASS] 1/5 identity rebuild byte-identical ({len(rebuilt):,} B, sha={hashlib.sha256(rebuilt).hexdigest()[:16]}…)")

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # 2. lens_hist probe n=1 partial UPD
        probe_out = td / "probe_lens_hist_0275.upd"
        cmd_probe(argparse.Namespace(
            pkg=str(tpl_path), slot="lens_hist", version="0x0275",
            out=str(probe_out), allow_same_version=False,
        ))
        pu = upd_format.Upd(probe_out.read_bytes())
        assert len(pu.records) == 1 and pu.records[0].name == "lens_hist" and pu.version == 0x0275
        print("[PASS] 2/5 lens_hist n=1 probe partial UPD")

        # 3. stock hm_d_nw_2nd rollback n=1 partial UPD (verbatim ciphertext)
        rb_out = td / "rollback_2nd_0278.upd"
        real_key = resolve_key(args.key_hex, args.key_file, required=False)
        cmd_rollback(argparse.Namespace(
            pkg=str(tpl_path), slot="hm_d_nw_2nd", version="0x0278",
            out=str(rb_out), key_hex=args.key_hex, key_file=args.key_file,
            allow_same_version=False,
        ))
        ru = upd_format.Upd(rb_out.read_bytes())
        orig_2nd = find_record(tpl, "hm_d_nw_2nd")
        assert len(ru.records) == 1 and ru.data(ru.records[0]) == tpl.data(orig_2nd)
        assert ru.records[0].logical == orig_2nd.logical == 0x0A380000
        print("[PASS] 3/5 stock hm_d_nw_2nd rollback partial UPD (ciphertext verbatim match)")

        # 4. custom model partial UPD encrypt -> pack -> 6-point check -> decrypt -> VPMN check
        model_out = td / "model_2nd_0277.upd"
        test_key_hex = real_key.hex() if real_key else "00112233445566778899aabbccddeeff"
        cmd_model(argparse.Namespace(
            pkg=str(tpl_path), slot="hm_d_nw_2nd", nb=str(nb_path), version="0x0277",
            out=str(model_out), key_hex=test_key_hex, key_file=None,
            allow_same_version=False, allow_tight_margin=False, allow_over_pool=False,
            allow_0x1000e=False, skip_key_check=(real_key is None),
        ))
        mode_note = "real key (template verified)" if real_key else "synthetic test key (pass --key-hex/LUMIX_AES_KEY for real-key check)"
        print(f"[PASS] 4/5 custom model hm_d_nw_2nd partial UPD round-trip ({mode_note})")

        # 5. Guardrail negative tests
        blocked = 0
        for bad_slot in ("compress_pr", "program", "loader1", "eep_fix"):
            try:
                cmd_model(argparse.Namespace(
                    pkg=str(tpl_path), slot=bad_slot, nb=str(nb_path), version="0x0277",
                    out=str(td / "bad.upd"), key_hex=test_key_hex, key_file=None,
                    allow_same_version=False, allow_tight_margin=False, allow_over_pool=False,
                    allow_0x1000e=False, skip_key_check=True,
                ))
            except SystemExit:
                blocked += 1
        assert blocked == 4, f"expected 4 blocked slots, got {blocked}"

        bad_nb = td / "bad.nb"
        bad_nb.write_bytes(b"NOPE" + b"\x00" * 1024)
        bad_vpmn_blocked = False
        try:
            cmd_model(argparse.Namespace(
                pkg=str(tpl_path), slot="hm_d_nw_2nd", nb=str(bad_nb), version="0x0277",
                out=str(td / "bad2.upd"), key_hex=test_key_hex, key_file=None,
                allow_same_version=False, allow_tight_margin=False, allow_over_pool=False,
                allow_0x1000e=False, skip_key_check=True,
            ))
        except SystemExit:
            bad_vpmn_blocked = True
        assert bad_vpmn_blocked, "bad VPMN was not blocked!"

        bad_ver_blocked = False
        try:
            cmd_probe(argparse.Namespace(
                pkg=str(tpl_path), slot="lens_hist", version="0x0274",
                out=str(td / "bad3.upd"), allow_same_version=False,
            ))
        except ValueError:
            bad_ver_blocked = True
        assert bad_ver_blocked, "non-bumped version was not blocked!"
        print("[PASS] 5/5 safety guardrails (boot-chain slots / bad VPMN / non-bumped version all blocked)")

    print("ALL 5 SELFTEST GROUPS PASSED")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe", help="Build n=1 harmless plaintext probe UPD (lens_hist/history, no key)")
    p_probe.add_argument("--pkg", required=True, help="Official S5m2XV27.bin")
    p_probe.add_argument("--slot", default="lens_hist", choices=SAFE_PROBE_SLOTS)
    p_probe.add_argument("--version", default="0x0275", help="Target version > 0x0274 (e.g. 0x0275 or 2.7.5)")
    p_probe.add_argument("--out", required=True, help="Output .upd path (store inside gitignored work/)")
    p_probe.add_argument("--allow-same-version", action="store_true")
    p_probe.set_defaults(func=cmd_probe)

    p_rb = sub.add_parser("rollback", help="Build n=1 stock model rollback UPD (verbatim ciphertext, no key needed)")
    p_rb.add_argument("--pkg", required=True, help="Official S5m2XV27.bin")
    p_rb.add_argument("--slot", default="hm_d_nw_2nd", choices=SAFE_MODEL_SLOTS)
    p_rb.add_argument("--version", default="0x0278", help="Target version higher than custom pack (e.g. 0x0278)")
    p_rb.add_argument("--out", required=True, help="Output rollback .upd path")
    p_rb.add_argument("--key-hex", default=None, help="Optional: also decrypt-verify SHA-256")
    p_rb.add_argument("--key-file", default=None)
    p_rb.add_argument("--allow-same-version", action="store_true")
    p_rb.set_defaults(func=cmd_rollback)

    p_mod = sub.add_parser("model", help="Build n=1 encrypted custom model partial UPD with VPMN + 6-point audit")
    p_mod.add_argument("--pkg", required=True, help="Official S5m2XV27.bin")
    p_mod.add_argument("--slot", default="hm_d_nw_2nd", choices=SAFE_MODEL_SLOTS)
    p_mod.add_argument("--nb", required=True, help="Compiled TIM-VX 0x00010014 NV12 .nb file")
    p_mod.add_argument("--version", default="0x0277", help="Target version > current (e.g. 0x0276 for 5th, 0x0277 for 2nd)")
    p_mod.add_argument("--out", required=True, help="Output .upd path (store inside gitignored work/)")
    p_mod.add_argument("--key-hex", default=None, help="32-hex-char AES-128 key (or set LUMIX_AES_KEY)")
    p_mod.add_argument("--key-file", default=None, help="Local key file with key=<32hex>")
    p_mod.add_argument("--allow-same-version", action="store_true")
    p_mod.add_argument("--allow-tight-margin", action="store_true", help="Allow <20 KB slot margin")
    p_mod.add_argument("--allow-over-pool", action="store_true", help="Allow pool.size > 677,376 B")
    p_mod.add_argument("--allow-0x1000e", action="store_true", help="Allow Acuity 0x0001000E fallback NBG")
    p_mod.add_argument("--skip-key-check", action="store_true", help="Skip template slot key verification (testing only)")
    p_mod.set_defaults(func=cmd_model)

    p_chk = sub.add_parser("check", help="Run 6-point installability audit on any .upd package")
    p_chk.add_argument("upd", help="Path to .upd/.bin package")
    p_chk.add_argument("--pkg", default=None, help="Optional official template to warn if version <= template")
    p_chk.add_argument("--key-hex", default=None)
    p_chk.add_argument("--key-file", default=None)
    p_chk.set_defaults(func=cmd_check)

    p_st = sub.add_parser("selftest", help="Run offline end-to-end selftest (no files left behind)")
    p_st.add_argument("--pkg", default=str(_THIS / ".." / ".." / "work" / "fw" / "S5m2XV27.bin"))
    p_st.add_argument("--nb", default=str(_THIS / ".." / ".." / "work" / "deploy_nb" / "v22a_fold_timvx_0x10014.nb"))
    p_st.add_argument("--key-hex", default=None)
    p_st.add_argument("--key-file", default=None)
    p_st.set_defaults(func=cmd_selftest)

    return ap


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
