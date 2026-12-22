#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 the LUMIX S5M2X research contributors (MIT License)
# Origin: lumix-s5m2x-research/tools/blindkey/upd_format.py
"""upd_format.py -- parse and rebuild LUMIX UPD update packages (v3 layout).

Everything below was re-derived from S5m2XV27.bin (179,207,168 B, model
MC8223X) and cross-checked against 11 other Panasonic packages (S5, S5M2,
S1, S1R, S1H, S1M2, S1RM2, BS1H, S5M2X v2.1/2.6/2.7).

    absolute  size   content
    --------  -----  ------------------------------------------------------
    0x000     0x200  header
       +0x00  4      "UPD\\0"
       +0x04  u32    0x200
       +0x08  u32    0x200
       +0x0C  16     model string, NUL padded              ("MC8223X")
       +0x1C  u16    version  = major<<8 | minor<<4 | build  (2.7.4 -> 0x0274)
       +0x1E  u16    the same value again
       +0x20  u32    0x00010004
       +0x24  u32    build stamp, 4 BCD-ish bytes MMDDhhmm (0x0220 1019 -> 02/20 10:19)
       +0x28  u32    0
       +0x2C  u32    3   (CRC mode)
       +0x30  u32    0
       +0x34  u32    3   (enc mode: 0 plain, 2 AES-128-CBC 10 rounds, 3 5 rounds)
       +0x38  u32    0x200
       +0x3C  u32    total data span = file_size - 0x200
       +0x40  u32    CRC32 over file[0x200:]
       +0x44  ...    zero
    0x200     0x20   "panasonic\\0" NUL padded
    0x220     64     ECDSA P-256 signature (r||s)
    0x260     0x40   zero
    0x2A0     0x40   verbatim copy of header[0x00:0x40]   <-- inside the CRC
    0x2E0     u32    first component file_offset
    0x2E4     u32    payload bytes = total span - first file_offset
    0x2E8     u32    record count
    0x2EC     92*n   records
       +0x00  12     name, NUL padded
       +0x0C  u32    file_offset  (add 0x200 for the absolute position)
       +0x10  u32    size
       +0x14  u32    logical offset
       +0x18  u32    flags: 2 = stored in clear, 3 = encrypted
       +0x1C  32     SHA-256 of the PLAINTEXT component
       +0x3C  16     AES-CBC IV
    ...       pad    zero up to the next 0x200 boundary
    data            components, contiguous, in record order, each one
                    `file_offset + 0x200` .. `+size`

The very same rules rebuild S5m2XV27.bin byte for byte (see upd_tool.py check).
"""
import hashlib
import os
import struct
import zlib

HEADER = 0x200
MODEL_OFF = 0x0C
VERSION_OFF = 0x1C
STAMP_OFF = 0x24
ENCMODE_OFF = 0x34
SPAN_OFF = 0x3C
CRC_OFF = 0x40
SIG_OFF = 0x220
DIRCOPY_OFF = 0x2A0
FIRSTOFF_OFF = 0x2E0
PAYLOAD_OFF = 0x2E4
COUNT_OFF = 0x2E8
REC_OFF = 0x2EC
REC = 92
DATA_ALIGN = 0x200


def _align_up(v, a=DATA_ALIGN):
    return (v + a - 1) // a * a


class Record(object):
    __slots__ = ("index", "name", "file_offset", "size", "logical", "flags", "sha256", "iv")

    def __init__(self, index, name, file_offset, size, logical, flags, sha256, iv):
        self.index = index
        self.name = name
        self.file_offset = file_offset
        self.size = size
        self.logical = logical
        self.flags = flags
        self.sha256 = sha256
        self.iv = iv

    @property
    def encrypted(self):
        return self.flags == 3

    def __repr__(self):
        return "<rec %d %s off=0x%X size=%d flags=%d>" % (
            self.index, self.name, self.file_offset, self.size, self.flags)


class Upd(object):
    def __init__(self, raw):
        self.raw = raw
        if raw[:4] != b"UPD\x00":
            raise ValueError("not a UPD package")
        self.model = raw[MODEL_OFF:MODEL_OFF + 16].split(b"\x00")[0].decode("latin1")
        self.version = struct.unpack_from("<H", raw, VERSION_OFF)[0]
        self.stamp = struct.unpack_from("<I", raw, STAMP_OFF)[0]
        self.enc_mode = struct.unpack_from("<I", raw, ENCMODE_OFF)[0]
        self.span = struct.unpack_from("<I", raw, SPAN_OFF)[0]
        self.crc = struct.unpack_from("<I", raw, CRC_OFF)[0]
        self.signature = raw[SIG_OFF:SIG_OFF + 64]
        self.records = self._toc()

    # ------------------------------------------------------------- parsing
    def _toc(self):
        out, i = [], REC_OFF
        for k in range(4096):
            if i + REC > len(self.raw):
                break
            name = self.raw[i:i + 12].split(b"\x00")[0]
            if not name or any(c < 0x20 or c > 0x7E for c in name):
                break
            off, size, logical, flags = struct.unpack_from("<IIII", self.raw, i + 0x0C)
            out.append(Record(len(out), name.decode("latin1"), off, size, logical, flags,
                              self.raw[i + 0x1C:i + 0x3C], self.raw[i + 0x3C:i + 0x4C]))
            i += REC
        return out

    def data(self, rec):
        """the bytes as they sit in the package (ciphertext for encrypted records)"""
        s = rec.file_offset + HEADER
        return self.raw[s:s + rec.size]

    def plaintext(self, rec, key, aes=None):
        """decrypt with the 5-round cipher when the record is encrypted"""
        b = self.data(rec)
        if rec.flags == 3 and rec.size:
            if aes is None:
                import lumix_aes5 as aes
            return aes.cbc_decrypt(b, key, rec.iv)
        return b

    def crc_ok(self):
        return self.crc == (zlib.crc32(self.raw[HEADER:]) & 0xFFFFFFFF)

    def describe_version(self):
        v = self.version
        return "%d.%d.%d" % ((v >> 8) & 0xFF, (v >> 4) & 0xF, v & 0xF)

    def describe_stamp(self):
        b = struct.pack(">I", self.stamp)
        return "%02X/%02X %02X:%02X" % (b[0], b[1], b[2], b[3])

    # ------------------------------------------------------------- building
    @classmethod
    def build(cls, template, records, key=None, aes=None, version=None, stamp=None):
        """Rebuild a package.

        template : bytes of the package the record table/signature/header come from
        records  : list of dicts in final order, keys
                     name        (str, <=12 chars)
                     logical     (int)
                     flags       (2 clear / 3 encrypted)
                     plaintext   (bytes)         -- required unless raw is given
                     raw         (bytes, optional) -- ciphertext, skips encryption
                     iv          (bytes16, optional; default: from the template
                                  record of the same name, else zeros)
                     size        (int, optional; default len(plaintext/raw))
        key      : 16-byte AES key, needed for every flags=3 record without `raw`
        """
        tpl = template
        if len(tpl) < HEADER:
            raise ValueError("template too short")
        if aes is None:
            import lumix_aes5 as aes

        # ---- resolve names -> (bytes, iv) and lay the data area out
        tpl_by_name = {}
        for r in cls(tpl).records:
            tpl_by_name.setdefault(r.name, []).append(r)
        used = {}
        first_off = _align_up(REC_OFF + len(records) * REC) - HEADER
        cur = first_off
        plan = []
        for k, spec in enumerate(records):
            name = spec["name"]
            if len(name.encode("latin1")) > 12:
                raise ValueError("component name too long: %r" % name)
            flags = int(spec.get("flags", 2))
            iv = spec.get("iv")
            if iv is None:
                occ = used.get(name, 0)
                cand = tpl_by_name.get(name, [])
                iv = cand[occ].iv if occ < len(cand) else b"\x00" * 16
            used[name] = used.get(name, 0) + 1
            if "raw" in spec and spec["raw"] is not None:
                blob = spec["raw"]
                plain = spec.get("plaintext")
            else:
                plain = spec["plaintext"]
                if flags == 3 and len(plain):
                    if key is None:
                        raise ValueError("key required to encrypt %r" % name)
                    blob = aes.cbc_encrypt(plain, key, iv)
                else:
                    blob = plain
            if len(iv) != 16:
                raise ValueError("iv must be 16 bytes for %r" % name)
            size = int(spec.get("size", len(blob)))
            if size != len(blob):
                raise ValueError("%r: size %d != blob %d" % (name, size, len(blob)))
            if size % DATA_ALIGN:
                raise ValueError("%r: size %d is not a multiple of 0x%X -- the next "
                                 "component would start unaligned" % (name, size, DATA_ALIGN))
            if plain is not None:
                digest = hashlib.sha256(plain).digest()
            else:
                digest = spec.get("sha256")
                if digest is None:
                    raise ValueError("%r: need plaintext or sha256" % name)
            plan.append(dict(spec=spec, name=name, logical=int(spec.get("logical", 0)),
                             flags=flags, iv=iv, blob=blob, size=size, sha=digest,
                             file_offset=cur))
            cur += size
        total_span = cur

        # ---- header
        head = bytearray(tpl[:HEADER])
        if version is not None:
            struct.pack_into("<H", head, VERSION_OFF, int(version) & 0xFFFF)
            struct.pack_into("<H", head, VERSION_OFF + 2, int(version) & 0xFFFF)
        if stamp is not None:
            struct.pack_into("<I", head, STAMP_OFF, int(stamp) & 0xFFFFFFFF)
        struct.pack_into("<I", head, SPAN_OFF, total_span)
        struct.pack_into("<I", head, CRC_OFF, 0)
        # ---- the 0x200..0x2EC directory preamble (copy of header[0:0x40])
        preamble = bytearray(tpl[HEADER:REC_OFF])          # 0xEC bytes: panasonic + sig + hdr copy
        preamble[0xA0:0xE0] = head[0x00:0x40]              # header copy at 0x2A0
        struct.pack_into("<I", preamble, FIRSTOFF_OFF - HEADER, first_off)
        struct.pack_into("<I", preamble, PAYLOAD_OFF - HEADER, total_span - first_off)
        struct.pack_into("<I", preamble, COUNT_OFF - HEADER, len(plan))

        # ---- record table
        toc = bytearray()
        for p in plan:
            r = bytearray(REC)
            nb = p["name"].encode("latin1")
            r[0:len(nb)] = nb
            struct.pack_into("<IIII", r, 0x0C, p["file_offset"], p["size"], p["logical"], p["flags"])
            r[0x1C:0x3C] = p["sha"]
            r[0x3C:0x4C] = p["iv"]
            toc += r
        toc += b"\x00" * (_align_up(REC_OFF + len(plan) * REC) - REC_OFF - len(plan) * REC)

        out = bytearray()
        out += head
        out += preamble
        out += toc
        for p in plan:
            out += p["blob"]
        assert len(out) == HEADER + total_span, (len(out), HEADER + total_span)
        crc = zlib.crc32(bytes(out[HEADER:])) & 0xFFFFFFFF
        struct.pack_into("<I", out, CRC_OFF, crc)
        return bytes(out)


def load_key(path=None):
    """read the `key=` line of a local key file (never print or copy the value)

    The default is `key.txt` next to this module, so the toolkit is portable.
    """
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "key.txt")
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("key="):
            return bytes.fromhex(line[4:].strip())
    raise SystemExit("no key= line in %s" % path)
