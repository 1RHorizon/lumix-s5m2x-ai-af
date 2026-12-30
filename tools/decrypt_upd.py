#!/usr/bin/env python3
"""Decrypt selected (or all) components from an official LUMIX UPD package.

Security: NEVER hardcode the AES key in source files. Pass via --key-hex or LUMIX_AES_KEY env var.
Outputs should be placed inside a .gitignore'd directory (e.g. work/v27_decrypted/).
"""
import argparse
import hashlib
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
if _THIS not in sys.path:
    sys.path.insert(0, _THIS)

import lumix_aes5  # noqa: E402
import upd_format  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pkg", required=True, help="Path to official S5m2XV27.bin")
    ap.add_argument("--out-dir", required=True, help="Output directory (must be gitignored)")
    ap.add_argument("--key-hex", default=os.environ.get("LUMIX_AES_KEY"), help="32-char hex AES-128 key")
    ap.add_argument("--filter", nargs="*", default=["hm_d_nw_", "compress_pr"],
                    help="Substrings to match component names (use --all to decrypt everything)")
    ap.add_argument("--all", action="store_true", help="Decrypt all non-empty components")
    args = ap.parse_args()

    if not args.key_hex or len(args.key_hex.strip()) != 32:
        ap.error("Provide a 32-hex-char AES key via --key-hex or LUMIX_AES_KEY")
    key = bytes.fromhex(args.key_hex.strip())

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.pkg, "rb") as f:
        fw = f.read()

    pkg = upd_format.Upd(fw)
    if not pkg.crc_ok():
        print("ERROR: UPD package failed outer CRC32@0x40 check (corrupted package?)", file=sys.stderr)
        sys.exit(2)
    ok_cnt = 0
    for rec in pkg.records:
        if rec.size == 0:
            continue
        if not args.all and not any(sub in rec.name for sub in args.filter):
            continue
        raw = fw[upd_format.HEADER + rec.file_offset : upd_format.HEADER + rec.file_offset + rec.size]
        if rec.encrypted:
            pt = lumix_aes5.cbc_decrypt(raw, key, rec.iv, nr=5)
        else:
            pt = raw
        got_sha = hashlib.sha256(pt).digest()
        match = (got_sha == rec.sha256)
        status = "OK" if match else "SHA_MISMATCH"
        out_name = f"{rec.index:02d}_{rec.name}.bin"
        print(f"[{status}] {out_name:24s} size={rec.size:10d} logical=0x{rec.logical:08X} enc={int(rec.encrypted)}")
        if not match:
            print(f"Refusing to write corrupted plaintext for {out_name}", file=sys.stderr)
            sys.exit(3)
        out_path = os.path.join(args.out_dir, out_name)
        with open(out_path, "wb") as out_f:
            out_f.write(pt)
        ok_cnt += 1
    print(f"Decrypted and SHA-256 verified {ok_cnt} components into {args.out_dir}")


if __name__ == "__main__":
    main()
