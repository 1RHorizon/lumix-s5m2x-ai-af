#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pack_full_upd.py -- Build and strictly audit 58-component full LUMIX UPD packages for S5M2X V2.7 / S5M2 V3.7.

Why full 58-component packages:
  Real-camera testing and disassembly confirmed that the S5M2X / S5M2 menu updater
  (`MENU -> Setup -> Version Disp. -> Firmware Update`) requires a full 58-component
  UPD (179,207,168 B) and rejects n=1 partial packages with "未找到固件更新文件".

Safety boundaries (hard-enforced):
  * Allowlist ONLY `eep_fix` (from the camera's own F-region EEPROM dump + explicit policy 0|1
    and optional version stamp sync at +0x181E2/+0x181E4) and optionally ONE NPU slot
    (`hm_d_nw_1st`..`hm_d_nw_7th`).
  * All remaining 56-57 components (including loader1, program, compress_pr, eep_adj,
    kizu_data, vkizu_data, usbcharge) are copied BIT-FOR-BIT VERBATIM from the official
    template UPD (S5m2XV27.bin or S5m2_V37.bin: ciphertext + IV + logical + SHA-256 untouched).
  * Verifies the AES key against official `eep_fix` and `hm_d_nw_2nd` BEFORE encrypting.
  * Verifies user's F-region dump differs from official `eep_fix` ONLY at known safe
    offsets (`+0x1C042` model case 'm'->'M', `+0x1801A` policy word, `+0x181E2..+0x181E5`
    eep_fix version stamp).
  * Enforces exact 179,207,168 B output, 58 records, high-12-bit version bump, outer CRC32,
    VPMN pre/post checks, decrypt round-trip byte equality, and 58-record diff audit.
  * Never hardcodes, logs, or prints the AES key (pass via LUMIX_AES_KEY, --key-hex, or --key-file).
"""
import argparse
import hashlib
import re
import struct
import sys
import zlib
from pathlib import Path

_THIS = Path(__file__).resolve().parent
if str(_THIS) not in sys.path:
    sys.path.insert(0, str(_THIS))

import pack_partial_upd as ppu  # noqa: E402
import lumix_aes5  # noqa: E402
import upd_format  # noqa: E402

EXPECTED_FULL_RECORDS = 58
EXPECTED_FULL_SIZE = 179_207_168
EEP_FIX_SIZE = 0x20000       # 131,072 B (4096 rows x 16 u16 LE words)
POLICY_OFFSET = 0x1801A      # Hc00 Ld (word 0xC00D -> byte 0x1801A), u16 LE: 0 or 1
VERSION_STAMP_OFFSET = 0x181E2  # 2x u16 LE eep_fix version stamp (synced to --version as EEPROM write receipt)
MODEL_CASE_OFFSET = 0x1C042  # "S5m2X"/"S5m2" (0x6D) in official static vs "S5M2X"/"S5M2" (0x4D) on real camera
SAFE_EEP_FIX_DIFF_OFFSETS = frozenset((
    MODEL_CASE_OFFSET,
    POLICY_OFFSET, POLICY_OFFSET + 1,
    VERSION_STAMP_OFFSET, VERSION_STAMP_OFFSET + 1,
    VERSION_STAMP_OFFSET + 2, VERSION_STAMP_OFFSET + 3,
))

_ROW_RE = re.compile(r"^H([0-9a-fA-F]{3})\s+(.+)$")


def parse_eep_fix_txt(txt_path):
    """Parse camera Service-Mode S5M2XF.TXT dump into exact 131,072-byte binary."""
    text = Path(txt_path).read_text(encoding="ascii", errors="strict")
    rows = {}
    for line in text.splitlines():
        s = line.strip()
        m = _ROW_RE.match(s)
        if not m:
            continue
        row_idx = int(m.group(1), 16)
        tokens = [t.strip() for t in m.group(2).split(",") if t.strip()]
        if len(tokens) != 16:
            raise ValueError(f"S5M2XF row H{row_idx:03X}: expected 16 words, got {len(tokens)}")
        words = [int(t, 16) for t in tokens]
        if any(not (0 <= w <= 0xFFFF) for w in words):
            raise ValueError(f"S5M2XF row H{row_idx:03X}: word out of u16 range")
        rows[row_idx] = words

    if len(rows) != 4096:
        raise ValueError(f"S5M2XF parsed {len(rows)} rows, expected exactly 4096 (H000..Hfff)")

    buf = bytearray(EEP_FIX_SIZE)
    for row_idx in range(4096):
        if row_idx not in rows:
            raise ValueError(f"S5M2XF missing row H{row_idx:03X}")
        struct.pack_into("<16H", buf, row_idx * 32, *rows[row_idx])
    return bytes(buf)


def build_user_eep_fix(tpl_eep_fix_pt, eep_fix_txt_path, policy, version=None):
    """Build 131,072 B eep_fix from camera's F-region TXT dump with strict diff guardrails."""
    if len(tpl_eep_fix_pt) != EEP_FIX_SIZE:
        raise ValueError(f"official eep_fix size {len(tpl_eep_fix_pt)} != {EEP_FIX_SIZE}")
    if policy not in (0, 1):
        raise ValueError(f"policy must be 0 or 1, got {policy!r}")

    user_raw = parse_eep_fix_txt(eep_fix_txt_path)
    raw_diffs = [i for i in range(EEP_FIX_SIZE) if user_raw[i] != tpl_eep_fix_pt[i]]
    unexpected = [i for i in raw_diffs if i not in SAFE_EEP_FIX_DIFF_OFFSETS]
    if unexpected:
        preview = ", ".join(f"+0x{o:05X}" for o in unexpected[:8])
        raise SystemExit(
            f"REFUSED: user eep_fix TXT differs from official template eep_fix at {len(unexpected)} "
            f"unexpected offset(s): {preview}"
        )

    out = bytearray(user_raw)
    struct.pack_into("<H", out, POLICY_OFFSET, policy)
    if version is not None:
        v = int(version) & 0xFFFF
        struct.pack_into("<HH", out, VERSION_STAMP_OFFSET, v, v)
    final_bytes = bytes(out)

    final_diffs = [
        (i, tpl_eep_fix_pt[i], final_bytes[i])
        for i in range(EEP_FIX_SIZE)
        if final_bytes[i] != tpl_eep_fix_pt[i]
    ]
    return final_bytes, final_diffs


def _verify_key_against_template(tpl, key):
    """Verify AES key against official eep_fix and hm_d_nw_2nd before encrypting anything."""
    for name in ("eep_fix", "hm_d_nw_2nd"):
        rec = ppu.find_record(tpl, name)
        pt = tpl.plaintext(rec, key, aes=lumix_aes5)
        if hashlib.sha256(pt).digest() != rec.sha256:
            raise SystemExit(f"REFUSED: AES key failed SHA-256 verification on official {name}")


def _verify_template_integrity(tpl_bytes, tpl, key=None):
    """Verify official template UPD integrity (outer CRC32 + structure + all 58 plaintext SHA-256 when key is given)."""
    if not tpl.crc_ok():
        raise SystemExit(
            "REFUSED: official template UPD failed outer CRC32@0x40 check (template file may be corrupted)"
        )
    tpl_audit = ppu.check_upd(tpl_bytes, key=key, check_vpmn=False, require_key=(key is not None))
    if not tpl_audit["ok"]:
        failed = [f"{name} ({detail})" for name, ok, detail in tpl_audit["checks"] if not ok]
        raise SystemExit("REFUSED: official template UPD failed full integrity audit: " + "; ".join(failed))


def audit_full_upd(
    pkg_bytes,
    tpl,
    expected_modified,
    expected_plaintexts=None,
    key=None,
    allow_same_version=False,
    require_decrypt=True,
    require_exact_modified=True,
):
    """Strict full-package audit comparing all 58 records against official S5m2XV27.bin."""
    u = upd_format.Upd(pkg_bytes)
    checks = []
    vpmn_details = []

    # 1. Exact full size & 58-record count
    shape_ok = (
        len(pkg_bytes) == EXPECTED_FULL_SIZE
        and len(tpl.raw) == EXPECTED_FULL_SIZE
        and len(u.records) == EXPECTED_FULL_RECORDS
        and len(tpl.records) == EXPECTED_FULL_RECORDS
    )
    checks.append((
        "完整包尺寸与组件数 (179,207,168 B / 58 recs)",
        shape_ok,
        f"size={len(pkg_bytes):,} B, recs={len(u.records)}",
    ))

    # 2. panasonic marker @0x200
    marker_ok = pkg_bytes[0x200:0x20A] == b"panasonic\x00" and pkg_bytes[0x20A:0x220] == b"\x00" * 22
    checks.append(("panasonic marker @0x200", marker_ok, "exact" if marker_ok else "MISMATCH"))

    # 3. Four version copies + menu high-12-bit bump
    v1 = struct.unpack_from("<H", pkg_bytes, 0x1C)[0]
    v2 = struct.unpack_from("<H", pkg_bytes, 0x1E)[0]
    v3 = struct.unpack_from("<H", pkg_bytes, 0x2BC)[0]
    v4 = struct.unpack_from("<H", pkg_bytes, 0x2BE)[0]
    hi12_ok = allow_same_version or ((v1 >> 4) > (tpl.version >> 4))
    ver_ok = (v1 == v2 == v3 == v4) and hi12_ok
    checks.append((
        "四处版本一致且高12位递增",
        ver_ok,
        f"{ppu.fmt_version(v1)} (template {ppu.fmt_version(tpl.version)})",
    ))

    # 4. Header copy @0x2A0 == header[0:0x40] + safe header fields
    hdr_copy_ok = pkg_bytes[0x2A0:0x2E0] == pkg_bytes[0x00:0x40]
    utype = struct.unpack_from("<I", pkg_bytes, 0x20)[0]
    crc_mode = struct.unpack_from("<I", pkg_bytes, 0x2C)[0]
    enc_mode = struct.unpack_from("<I", pkg_bytes, 0x34)[0]
    hdr_ok = hdr_copy_ok and utype == 0x00010004 and crc_mode == 3 and enc_mode == 3 and u.model in ppu.EXPECTED_MODELS
    checks.append((
        "头部副本 @0x2A0 与关键字段",
        hdr_ok,
        f"model={u.model} u_type=0x{utype:08X} crc_mode={crc_mode} enc_mode={enc_mode}",
    ))

    # 5. Outer CRC32 @0x40
    calc_crc = zlib.crc32(pkg_bytes[upd_format.HEADER:]) & 0xFFFFFFFF
    crc_ok = (u.crc == calc_crc)
    checks.append(("CRC32@0x40 正确", crc_ok, f"0x{u.crc:08X}"))

    # 6. Span / offsets / alignment (including per-record contiguity & 0x200 alignment)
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
        count == EXPECTED_FULL_RECORDS
        and first_off == exp_first
        and payload_sz == sum_sizes
        and u.span == first_off + payload_sz
        and len(pkg_bytes) == upd_format.HEADER + u.span
        and offsets_ok
    )
    checks.append((
        "数据跨度自洽",
        span_ok,
        f"first_off=0x{first_off:X} payload={payload_sz:,} total={len(pkg_bytes):,}",
    ))

    # 7. Strict 58-component diff & round-trip decrypt check
    expected_set = set(expected_modified)
    actual_modified = []
    meta_errors = []
    rt_errors = []
    skipped_decrypt = []
    verified_expected = set()
    rec_names = {r.name for r in u.records}
    missing_expected = sorted(expected_set - rec_names)
    if missing_expected:
        meta_errors.append(f"expected target slot(s) missing from package: {missing_expected}")

    if len(u.records) == len(tpl.records):
        for r, tr in zip(u.records, tpl.records):
            if (r.name, r.file_offset, r.size, r.logical, r.flags, r.iv) != (
                tr.name, tr.file_offset, tr.size, tr.logical, tr.flags, tr.iv
            ):
                meta_errors.append(f"rec[{r.index}] {r.name} metadata diverged from template")
                continue
            ct_same = (u.data(r) == tpl.data(tr))
            sha_same = (r.sha256 == tr.sha256)
            if not (ct_same and sha_same):
                actual_modified.append(r.name)

            if r.name in expected_set:
                if key is not None:
                    dec_pt = u.plaintext(r, key, aes=lumix_aes5)
                    got_sha = hashlib.sha256(dec_pt).digest()
                    if got_sha != r.sha256:
                        rt_errors.append(f"{r.name}: decrypted SHA-256 mismatch")
                    if expected_plaintexts and r.name in expected_plaintexts:
                        if dec_pt != expected_plaintexts[r.name]:
                            rt_errors.append(f"{r.name}: decrypt round-trip != expected plaintext")
                    if r.name in ppu.SAFE_MODEL_SLOTS:
                        vr = ppu.validate_vpmn_bytes(
                            dec_pt,
                            slot=r.name,
                            allow_tight_margin=True,
                            allow_over_pool=True,
                            allow_0x1000e=True,
                        )
                        vpmn_details.append((r.name, vr))
                        if not vr["ok"]:
                            rt_errors.append(f"{r.name}: post-decrypt VPMN invalid: {vr['errors']}")
                    verified_expected.add(r.name)
                elif r.flags == 3:
                    skipped_decrypt.append(r.name)
            else:
                if not (ct_same and sha_same):
                    meta_errors.append(f"UNEXPECTED modification in untouched component {r.name}")

    if skipped_decrypt and require_decrypt:
        rt_errors.append(
            f"AES key not provided; cannot verify decrypted SHA-256/VPMN for {skipped_decrypt} "
            "(pass --key-hex/--key-file/LUMIX_AES_KEY, or --allow-no-key for ciphertext-diff only)"
        )
    if expected_plaintexts and key is not None:
        unverified = sorted(set(expected_plaintexts.keys()) - verified_expected)
        if unverified:
            meta_errors.append(f"expected plaintext(s) not verified in output: {unverified}")

    actual_set = set(actual_modified)
    mod_match_ok = (actual_set == expected_set) if require_exact_modified else actual_set.issubset(expected_set)
    if not mod_match_ok and not meta_errors:
        meta_errors.append(f"modified set {sorted(actual_set)} != expected {sorted(expected_set)}")

    diff_ok = (not meta_errors) and (not rt_errors) and mod_match_ok
    diff_note = (
        f"modified={actual_modified or ['(none)']} (expected={sorted(expected_set)}), "
        f"untouched_verbatim={EXPECTED_FULL_RECORDS - len(actual_modified)}/{EXPECTED_FULL_RECORDS}"
    )
    if skipped_decrypt and not require_decrypt:
        diff_note += f" | WARN: decrypt & VPMN check SKIPPED (no key) for {skipped_decrypt}"
    if meta_errors or rt_errors:
        diff_note += " | ERRORS: " + "; ".join(meta_errors + rt_errors)
    diff_label = (
        "58组件白名单差分与解密回环校验"
        if not (skipped_decrypt and not require_decrypt)
        else "58组件白名单差分校验（已跳过解密回环与VPMN）"
    )
    checks.append((diff_label, diff_ok, diff_note))

    return {
        "ok": all(ok for _, ok, _ in checks),
        "upd": u,
        "checks": checks,
        "modified": actual_modified,
        "vpmn": vpmn_details,
    }


def print_full_audit(res):
    u = res["upd"]
    print(f"Full UPD Audit: model={u.model} version={ppu.fmt_version(u.version)} records={len(u.records)} size={len(u.raw):,} B")
    for name, ok, detail in res["checks"]:
        print(f"  [{'OK' if ok else 'FAIL':4s}] {name}: {detail}")
    for slot, vr in res["vpmn"]:
        tag = "PASS" if vr["ok"] else "FAIL"
        print(
            f"  VPMN[{slot}]: {tag} ver=0x{vr['version']:08X} hw=0x{vr['hw_target']:02X} "
            f"pool={vr['pool_size']:,} content={vr['sec_end']:,} margin={vr['margin']:,} "
            f"ops=SH:{vr['sh']}/NN:{vr['nn']}/TP:{vr['tp']}/empty:{vr['empty_ops']}"
        )


def cmd_build(args):
    ppu.refuse_same_path(args.out, args.pkg)
    tpl_bytes = Path(args.pkg).read_bytes()
    tpl = upd_format.Upd(tpl_bytes)
    if len(tpl_bytes) != EXPECTED_FULL_SIZE or len(tpl.records) != EXPECTED_FULL_RECORDS:
        raise SystemExit(
            f"REFUSED: template {args.pkg} is not an official 58-rec S5M2X V2.7 / S5M2 V3.7 UPD "
            f"(size={len(tpl_bytes)}, recs={len(tpl.records)})"
        )
    if not tpl.crc_ok():
        raise SystemExit(
            f"REFUSED: template {args.pkg} failed outer CRC32@0x40 check (official package corrupted?)"
        )

    ver = ppu.parse_version(args.version)
    if not args.allow_same_version and (ver >> 4) <= (tpl.version >> 4):
        raise SystemExit(
            f"REFUSED: target version {ppu.fmt_version(ver)} must bump high-12-bit above "
            f"template {ppu.fmt_version(tpl.version)} (e.g. 0x0280, 0x0290, ...)"
        )

    if args.slot and not args.nb:
        raise SystemExit("--slot requires --nb")
    if args.nb and not args.slot:
        raise SystemExit("--nb requires --slot")
    if args.slot and args.slot not in ppu.SAFE_MODEL_SLOTS:
        raise SystemExit(f"REFUSED: slot must be one of {ppu.SAFE_MODEL_SLOTS}, got {args.slot!r}")
    if args.slot:
        try:
            slot_rec = ppu.find_record(tpl, args.slot)
        except ValueError as exc:
            raise SystemExit(f"REFUSED: {exc}") from exc
        if slot_rec.flags != 3 or slot_rec.size != ppu.SLOT_SIZE:
            raise SystemExit(
                f"REFUSED: template slot {args.slot} has unexpected layout "
                f"(flags={slot_rec.flags}, size={slot_rec.size})"
            )

    key = ppu.resolve_key(args.key_hex, args.key_file, required=True)
    _verify_key_against_template(tpl, key)
    _verify_template_integrity(tpl_bytes, tpl, key=key)
    print("Template integrity verified: outer CRC32 + all 58 component plaintext SHA-256 OK")

    # 1. Build verified eep_fix from user's real F-region TXT dump + policy + version stamp
    eep_rec = ppu.find_record(tpl, "eep_fix")
    tpl_eep_pt = tpl.plaintext(eep_rec, key, aes=lumix_aes5)
    user_eep_pt, eep_diffs = build_user_eep_fix(tpl_eep_pt, args.eep_fix_txt, args.policy, version=ver)
    diff_summary = ", ".join(f"+0x{o:05X}:0x{a:02X}->0x{b:02X}" for o, a, b in eep_diffs)
    print(f"eep_fix prepared (policy={args.policy}, stamp={ppu.fmt_version(ver)}): {len(eep_diffs)} byte(s) vs template [{diff_summary}]")

    overrides = {"eep_fix": user_eep_pt}
    expected_changed = []
    if user_eep_pt != tpl_eep_pt:
        expected_changed.append("eep_fix")

    # 2. Optional custom model slot
    if args.slot:
        nb_raw = Path(args.nb).read_bytes()
        vr = ppu.validate_vpmn_bytes(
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
            raise SystemExit("REFUSED: VPMN pre-check failed")
        padded_nb = ppu.pad_nb_to_slot(nb_raw)
        overrides[args.slot] = padded_nb
        if padded_nb != tpl.plaintext(slot_rec, key, aes=lumix_aes5):
            expected_changed.append(args.slot)

    # 3. Assemble all 58 records: 56-57 verbatim ciphertext pass-through, 1-2 freshly encrypted
    records = []
    for r in tpl.records:
        if r.name in overrides:
            records.append({
                "name": r.name,
                "logical": r.logical,
                "flags": r.flags,
                "iv": r.iv,
                "plaintext": overrides[r.name],
            })
        else:
            records.append({
                "name": r.name,
                "logical": r.logical,
                "flags": r.flags,
                "iv": r.iv,
                "raw": tpl.data(r),
                "sha256": r.sha256,
            })

    out_bytes = upd_format.Upd.build(
        tpl_bytes,
        records=records,
        key=key,
        aes=lumix_aes5,
        version=ver,
    )

    # 4. Strict post-build audit
    audit = audit_full_upd(
        out_bytes,
        tpl,
        expected_modified=list(overrides.keys()),
        expected_plaintexts=overrides,
        key=key,
        allow_same_version=args.allow_same_version,
        require_decrypt=True,
        require_exact_modified=(set(expected_changed) == set(overrides.keys())),
    )
    print_full_audit(audit)
    if not audit["ok"]:
        raise SystemExit("AUDIT FAILED: refusing to write output")

    out_path = Path(args.out)
    ppu.atomic_write_bytes(out_path, out_bytes)
    sha_hex = hashlib.sha256(out_bytes).hexdigest()
    print(f"WROTE full 58-rec UPD -> {out_path} ({len(out_bytes):,} B, sha256={sha_hex})")


def cmd_check(args):
    tpl_bytes = Path(args.pkg).read_bytes()
    tpl = upd_format.Upd(tpl_bytes)
    key = ppu.resolve_key(args.key_hex, args.key_file, required=False)
    _verify_template_integrity(tpl_bytes, tpl, key=key)
    pkg_bytes = Path(args.upd).read_bytes()
    u = upd_format.Upd(pkg_bytes)

    modified = [
        r.name
        for r, tr in zip(u.records, tpl.records)
        if (u.data(r) != tpl.data(tr) or r.sha256 != tr.sha256)
    ]
    allowed = {"eep_fix", *ppu.SAFE_MODEL_SLOTS}
    unexpected = [n for n in modified if n not in allowed]
    audit = audit_full_upd(
        pkg_bytes,
        tpl,
        expected_modified=[n for n in modified if n in allowed],
        key=key,
        allow_same_version=True,
        require_decrypt=(not args.allow_no_key),
        require_exact_modified=False,
    )
    print_full_audit(audit)
    if unexpected:
        print(f"CRITICAL: non-allowlisted modified components: {unexpected}")
        sys.exit(2)
    if not audit["ok"]:
        sys.exit(2)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Build a 58-component full UPD (user eep_fix + optional NPU model)")
    pb.add_argument("--pkg", required=True, help="Official template UPD (S5m2XV27.bin or S5m2_V37.bin)")
    pb.add_argument("--eep-fix-txt", required=True, help="Camera's own F-region EEPROM dump (S5M2XF.TXT / S5M2F.TXT)")
    pb.add_argument("--policy", type=int, choices=(0, 1), default=1, help="Target policy at eep_fix+0x1801A (1=keep custom flashable, 0=factory)")
    pb.add_argument("--version", required=True, help="Target version with bumped high-12-bit (e.g. 0x0280, 0x0290, 0x0300)")
    pb.add_argument("--slot", default=None, choices=ppu.SAFE_MODEL_SLOTS, help="Optional single NPU slot to replace")
    pb.add_argument("--nb", default=None, help="Compiled TIM-VX 0x00010014 NV12 .nb file (requires --slot)")
    pb.add_argument("--out", required=True, help="Output .upd path (inside gitignored work/)")
    pb.add_argument("--key-hex", default=None, help="32-hex-char AES-128 key (or set LUMIX_AES_KEY)")
    pb.add_argument("--key-file", default=None)
    pb.add_argument("--allow-same-version", action="store_true")
    pb.add_argument("--allow-tight-margin", action="store_true")
    pb.add_argument("--allow-over-pool", action="store_true")
    pb.add_argument("--allow-0x1000e", action="store_true")
    pb.set_defaults(func=cmd_build)

    pc = sub.add_parser("check", help="Audit an existing 58-component full UPD against official template UPD")
    pc.add_argument("upd", help="Path to full .upd/.bin")
    pc.add_argument("--pkg", required=True, help="Official template UPD (S5m2XV27.bin or S5m2_V37.bin)")
    pc.add_argument("--key-hex", default=None)
    pc.add_argument("--key-file", default=None)
    pc.add_argument(
        "--allow-no-key",
        action="store_true",
        help="Allow ciphertext-only diff audit without AES key (skips decrypted SHA-256 & VPMN verification)",
    )
    pc.set_defaults(func=cmd_check)

    return ap


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
