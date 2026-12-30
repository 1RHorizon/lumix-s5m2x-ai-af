#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 the LUMIX S5M2X research contributors (MIT License)
# Origin: lumix-s5m2x-research/tools/blindkey/lumix_aes5.py
"""lumix_aes5.py -- "Panasonic 5-round AES-128-CBC".

What the camera actually does (verified against every component of
S5m2XV27.bin, see 141-UPD重打包工具链.md):

    * AES-128 key schedule, expanded but truncated to 6 round keys (nr = 5)
    * the final round has NO MixColumns (the usual AES convention)
    * CBC, per-component IV taken from the TOC record at +0x3C
    * key/IV order: ciphertext = E(plaintext xor previous block), first block
      xor IV.  Decryption confirmed; re-encryption reproduces the original
      ciphertext byte-for-byte.

Two implementations:
    cbc_decrypt   -- numpy T-table, batched (parallelisable), ~20 MB/s
    cbc_encrypt   -- pure python T-table, strictly sequential (CBC cannot be
                     parallelised for encryption), ~1.5 MB/s

The AES key is never hard-coded here; callers pass it in.
"""
import numpy as np

SBOX = bytes.fromhex(
    "637c777bf26b6fc53001672bfed7ab76"
    "ca82c97dfa5947f0add4a2af9ca472c0"
    "b7fd9326363ff7cc34a5e5f171d83115"
    "04c723c31896059a071280e2eb27b275"
    "09832c1a1b6e5aa0523bd6b329e32f84"
    "53d100ed20fcb15b6acbbe394a4c58cf"
    "d0efaafb434d338545f9027f503c9fa8"
    "51a3408f929d38f5bcb6da2110fff3d2"
    "cd0c13ec5f974417c4a77e3d645d1973"
    "60814fdc222a908846eeb814de5e0bdb"
    "e0323a0a4906245cc2d3ac629195e479"
    "e7c8376d8dd54ea96c56f4ea657aae08"
    "ba78252e1ca6b4c6e8dd741f4bbd8b8a"
    "703eb5664803f60e613557b986c11d9e"
    "e1f8981169d98e949b1e87e9ce5528df"
    "8ca1890dbfe6426841992d0fb054bb16")
RCON = (0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36)

INV_SBOX = bytearray(256)
for _i, _v in enumerate(SBOX):
    INV_SBOX[_v] = _i
INV_SBOX = bytes(INV_SBOX)


def _gmul(a, b):
    p = 0
    for _ in range(8):
        if b & 1:
            p ^= a
        hi = a & 0x80
        a = (a << 1) & 0xFF
        if hi:
            a ^= 0x1B
        b >>= 1
    return p


M2 = [_gmul(i, 2) for i in range(256)]
M3 = [_gmul(i, 3) for i in range(256)]
M9 = [_gmul(i, 9) for i in range(256)]
M11 = [_gmul(i, 11) for i in range(256)]
M13 = [_gmul(i, 13) for i in range(256)]
M14 = [_gmul(i, 14) for i in range(256)]


def _w(b0, b1, b2, b3):
    """pack four state bytes (rows 0..3 of one column) into one little-endian word"""
    return (b0 & 0xFF) | ((b1 & 0xFF) << 8) | ((b2 & 0xFF) << 16) | ((b3 & 0xFF) << 24)


def _rot(v, n):
    """rotate the byte lanes of a word: result_byte[i] = src_byte[(i - n) % 4]"""
    b = (v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF, (v >> 24) & 0xFF)
    return _w(b[(0 - n) % 4], b[(1 - n) % 4], b[(2 - n) % 4], b[(3 - n) % 4])


# ---- encryption T-tables: SubBytes folded in.  Te0[x] = (2S, S, S, 3S) ----
_TE0 = [_w(M2[SBOX[x]], SBOX[x], SBOX[x], M3[SBOX[x]]) for x in range(256)]
TE0 = tuple(_TE0)
TE1 = tuple(_rot(v, 1) for v in _TE0)
TE2 = tuple(_rot(v, 2) for v in _TE0)
TE3 = tuple(_rot(v, 3) for v in _TE0)

# ---- decryption T-tables: InvSubBytes folded in.  Td0[x] = (14I, 9I, 13I, 11I) ----
_TD0 = [_w(M14[INV_SBOX[x]], M9[INV_SBOX[x]], M13[INV_SBOX[x]], M11[INV_SBOX[x]])
        for x in range(256)]
TD0 = np.array(_TD0, dtype=np.uint32)
TD1 = np.array([_rot(v, 1) for v in _TD0], dtype=np.uint32)
TD2 = np.array([_rot(v, 2) for v in _TD0], dtype=np.uint32)
TD3 = np.array([_rot(v, 3) for v in _TD0], dtype=np.uint32)
SB = np.frombuffer(SBOX, dtype=np.uint8)
ISB = np.frombuffer(INV_SBOX, dtype=np.uint8)

# pure-python mirrors used by the sequential encrypter
_SB_L = list(SBOX)
_ISB_L = list(INV_SBOX)


# ---------------------------------------------------------------- key schedule
def expand_key(key, nr=5):
    """Standard AES-128 key expansion, truncated to nr+1 round keys."""
    assert len(key) == 16
    w = [list(key[i * 4:i * 4 + 4]) for i in range(4)]
    for i in range(4, 4 * (nr + 1)):
        t = list(w[i - 1])
        if i % 4 == 0:
            t = t[1:] + t[:1]
            t = [SBOX[b] for b in t]
            t[0] ^= RCON[i // 4 - 1]
        w.append([w[i - 4][j] ^ t[j] for j in range(4)])
    return [bytes(sum(w[r * 4:r * 4 + 4], [])) for r in range(nr + 1)]


def _rks_words(key, nr):
    """round keys as (nr+1, 4) uint32, column c little-endian (row 0 = LSB)"""
    out = np.empty((nr + 1, 4), dtype=np.uint32)
    for r, rk in enumerate(expand_key(key, nr)):
        for c in range(4):
            out[r, c] = _w(rk[4 * c], rk[4 * c + 1], rk[4 * c + 2], rk[4 * c + 3])
    return out


def _rks_words_py(key, nr):
    return [[_w(rk[4 * c], rk[4 * c + 1], rk[4 * c + 2], rk[4 * c + 3]) for c in range(4)]
            for rk in expand_key(key, nr)]


def _inv_mix_word(a):
    b0, b1, b2, b3 = a & 0xFF, (a >> 8) & 0xFF, (a >> 16) & 0xFF, (a >> 24) & 0xFF
    return _w(M14[b0] ^ M11[b1] ^ M13[b2] ^ M9[b3],
              M9[b0] ^ M14[b1] ^ M11[b2] ^ M13[b3],
              M13[b0] ^ M9[b1] ^ M14[b2] ^ M11[b3],
              M11[b0] ^ M13[b1] ^ M9[b2] ^ M14[b3])


def _xorb(b, rk_words):
    """uint32-ify a (N,16) byte state and xor a round key"""
    out = np.empty((b.shape[0], 4), dtype=np.uint32)
    for c in range(4):
        out[:, c] = (b[:, 4 * c].astype(np.uint32)
                     | (b[:, 4 * c + 1].astype(np.uint32) << 8)
                     | (b[:, 4 * c + 2].astype(np.uint32) << 16)
                     | (b[:, 4 * c + 3].astype(np.uint32) << 24)) ^ rk_words[c]
    return out


# ---------------------------------------------------------------- numpy core
def dec_blocks(v, ek):
    """v: (N,4) uint32 ciphertext words -> plaintext words.  ek: (6,4) pre-mixed."""
    w0 = v[:, 0] ^ ek[5, 0]
    w1 = v[:, 1] ^ ek[5, 1]
    w2 = v[:, 2] ^ ek[5, 2]
    w3 = v[:, 3] ^ ek[5, 3]
    for r in range(4, 0, -1):
        n0 = (TD0[w0 & 0xFF] ^ TD1[(w3 >> 8) & 0xFF] ^
              TD2[(w2 >> 16) & 0xFF] ^ TD3[w1 >> 24]) ^ ek[r, 0]
        n1 = (TD0[w1 & 0xFF] ^ TD1[(w0 >> 8) & 0xFF] ^
              TD2[(w3 >> 16) & 0xFF] ^ TD3[w2 >> 24]) ^ ek[r, 1]
        n2 = (TD0[w2 & 0xFF] ^ TD1[(w1 >> 8) & 0xFF] ^
              TD2[(w0 >> 16) & 0xFF] ^ TD3[w3 >> 24]) ^ ek[r, 2]
        n3 = (TD0[w3 & 0xFF] ^ TD1[(w2 >> 8) & 0xFF] ^
              TD2[(w1 >> 16) & 0xFF] ^ TD3[w0 >> 24]) ^ ek[r, 3]
        w0, w1, w2, w3 = n0, n1, n2, n3
    # round 0: InvShiftRows + InvSubBytes + AddRoundKey (no MixColumns)
    b = np.empty((v.shape[0], 16), dtype=np.uint8)
    ws = (w0, w1, w2, w3)
    for c in range(4):
        for rr in range(4):
            b[:, 4 * c + rr] = ISB[((ws[(c - rr) % 4]) >> (8 * rr)) & 0xFF]
    return _xorb(b, ek[0])


def _dec_keys(key, nr=5):
    dk = _rks_words(key, nr)
    ek = dk.copy()
    for r in range(1, nr):
        for c in range(4):
            ek[r, c] = _inv_mix_word(int(dk[r, c]))
    return ek


CHUNK = 1 << 19      # 524288 blocks = 8 MiB per batch


def cbc_decrypt(data, key, iv, nr=5):
    """pt = AES-5-CBC^-1(ct).  trailer not a multiple of 16 is copied verbatim."""
    ek = _dec_keys(key, nr)
    n = len(data) // 16
    if n == 0:
        return bytes(data)
    src = np.frombuffer(data, dtype=np.uint32, count=n * 4).reshape(n, 4)
    out = np.empty((n, 4), dtype=np.uint32)
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        out[s:e] = dec_blocks(src[s:e], ek)
    prev = np.empty_like(src)
    prev[0] = np.frombuffer(iv, dtype=np.uint32)
    prev[1:] = src[:-1]
    out ^= prev
    res = out.tobytes()
    if len(data) % 16:
        res += data[n * 16:]
    return res


# ---------------------------------------------------------------- sequential encrypter
def _enc_block_py(w0, w1, w2, w3, dk):
    r = dk[1]
    e0 = (TE0[w0 & 0xFF] ^ TE1[(w1 >> 8) & 0xFF] ^ TE2[(w2 >> 16) & 0xFF] ^ TE3[w3 >> 24]) ^ r[0]
    e1 = (TE0[w1 & 0xFF] ^ TE1[(w2 >> 8) & 0xFF] ^ TE2[(w3 >> 16) & 0xFF] ^ TE3[w0 >> 24]) ^ r[1]
    e2 = (TE0[w2 & 0xFF] ^ TE1[(w3 >> 8) & 0xFF] ^ TE2[(w0 >> 16) & 0xFF] ^ TE3[w1 >> 24]) ^ r[2]
    e3 = (TE0[w3 & 0xFF] ^ TE1[(w0 >> 8) & 0xFF] ^ TE2[(w1 >> 16) & 0xFF] ^ TE3[w2 >> 24]) ^ r[3]
    for rnd in (2, 3, 4):
        w0, w1, w2, w3 = e0, e1, e2, e3
        r = dk[rnd]
        e0 = (TE0[w0 & 0xFF] ^ TE1[(w1 >> 8) & 0xFF] ^ TE2[(w2 >> 16) & 0xFF] ^ TE3[w3 >> 24]) ^ r[0]
        e1 = (TE0[w1 & 0xFF] ^ TE1[(w2 >> 8) & 0xFF] ^ TE2[(w3 >> 16) & 0xFF] ^ TE3[w0 >> 24]) ^ r[1]
        e2 = (TE0[w2 & 0xFF] ^ TE1[(w3 >> 8) & 0xFF] ^ TE2[(w0 >> 16) & 0xFF] ^ TE3[w1 >> 24]) ^ r[2]
        e3 = (TE0[w3 & 0xFF] ^ TE1[(w0 >> 8) & 0xFF] ^ TE2[(w1 >> 16) & 0xFF] ^ TE3[w2 >> 24]) ^ r[3]
    # round 5: SubBytes + ShiftRows + AddRoundKey, no MixColumns
    ws = (e0, e1, e2, e3)
    r = dk[5]
    out = []
    for c in range(4):
        acc = r[c]
        for rr in range(4):
            acc ^= _SB_L[(ws[(c + rr) % 4] >> (8 * rr)) & 0xFF] << (8 * rr)
        out.append(acc & 0xFFFFFFFF)
    return out[0], out[1], out[2], out[3]


def cbc_encrypt(data, key, iv, nr=5):
    """ct = AES-5-CBC(pt).  Strictly sequential; ~1.5 MB/s.

    A repack does not need this for unchanged components: their ciphertext is
    copied from the source package (same key, same IV => same bytes).
    """
    dk = _rks_words_py(key, nr)
    n = len(data) // 16
    if n == 0:
        return bytes(data)
    src = np.frombuffer(data, dtype=np.uint32, count=n * 4).reshape(n, 4).tolist()
    ivw = list(np.frombuffer(iv, dtype=np.uint32))
    c0, c1, c2, c3 = ivw
    out = []
    r0 = dk[0]
    for blk in src:
        w0 = blk[0] ^ r0[0] ^ c0
        w1 = blk[1] ^ r0[1] ^ c1
        w2 = blk[2] ^ r0[2] ^ c2
        w3 = blk[3] ^ r0[3] ^ c3
        c0, c1, c2, c3 = _enc_block_py(w0, w1, w2, w3, dk)
        out.append((c0, c1, c2, c3))
    res = np.array(out, dtype=np.uint32).tobytes()
    if len(data) % 16:
        res += data[n * 16:]
    return res


def selftest():
    """Self-contained encrypt/decrypt round-trip check (plus optional work/aes5 cross-check if present)."""
    import os
    import sys

    ref_mod = None
    if os.path.isdir("work"):
        sys.path.insert(0, "work")
        try:
            import aes5 as ref_mod
        except ImportError:
            ref_mod = None

    key = bytes(range(16))
    iv = bytes(range(16, 32))
    ok = True
    for n_bytes in (16, 32, 80, 528, 535):
        pt = os.urandom(n_bytes)
        mine = cbc_encrypt(pt, key, iv, 5)
        rt_ok = (cbc_decrypt(mine, key, iv, 5) == pt)
        if ref_mod is not None and n_bytes % 16 == 0:
            ref = ref_mod.cbc_encrypt(pt, key, iv, 5, False)
            back = cbc_decrypt(ref, key, iv, 5)
            print("  len=%-4d enc==ref %-5s dec(ref)==pt %-5s roundtrip %-5s"
                  % (n_bytes, mine == ref, back == pt, rt_ok))
            ok &= (mine == ref) and (back == pt) and rt_ok
        else:
            print("  len=%-4d roundtrip %-5s" % (n_bytes, rt_ok))
            ok &= rt_ok
    return ok


if __name__ == "__main__":
    print("selftest:", "OK" if selftest() else "FAIL")
