import struct
import sys
from pathlib import Path

def parse_vpmn(path):
    data = Path(path).read_bytes()
    size = len(data)
    magic = data[0:4]
    version, hw_target = struct.unpack_from("<II", data, 4)
    net_name = data[0x0C:0x4C].split(b"\x00", 1)[0].decode("ascii", errors="replace")
    layer_cnt, op_cnt, in_cnt, out_cnt, feat_db = struct.unpack_from("<5I", data, 0x4C)
    pool_size, pool_align, pool_base = struct.unpack_from("<3I", data, 0x15C)
    axi_base, axi_size, vip_base, vip_size = struct.unpack_from("<4I", data, 0x168)

    sec_names = [
        "input_table", "output_table", "layer_table", "operation_table",
        "LCD_table", "LCD", "nn_op_data", "tp_op_data",
        "sh_op_data", "patch_data", "layer_param", "sw_op_data",
        "hw_init_op", "ICD_table", "ICD", "ppu_param",
    ]
    secs = {}
    for i, name in enumerate(sec_names):
        off, sz = struct.unpack_from("<II", data, 0x178 + i * 8)
        secs[name] = (off, sz)

    print(f"=== VPMN Report: {path} ({size:,} B / slot limit 1,441,792 B) ===")
    valid_magic = magic == b"VPMN"
    valid_version = version <= 0x00010014
    valid_target = hw_target == 0x84
    fits_slot = size <= 0x160000
    print(f"magic      : {magic!r} -> {'PASS' if valid_magic else 'FAIL'}")
    print(f"version    : 0x{version:08X}  (camera max: 0x00010014 -> {'PASS' if valid_version else 'FAIL'})")
    print(f"hw_target  : 0x{hw_target:02X}        (camera req: 0x84       -> {'PASS' if valid_target else 'FAIL'})")
    print(f"network    : {net_name}")
    print(f"counts     : layers={layer_cnt}, ops={op_cnt}, inputs={in_cnt}, outputs={out_cnt}, feat_db=0x{feat_db:X}")
    print(f"memory     : pool.size={pool_size:,}, vip_sram.size={vip_size:,}")

    print("slot fit (<=0x160000):", "PASS" if fits_slot else "FAIL (exceeds 1.44 MB)")
    oob = [name for name, (off, length) in secs.items() if off + length > size]
    print("section bounds:", "ALL PASS" if not oob else f"FAIL OOB: {oob}")
    if oob or not (valid_magic and valid_version and valid_target and fits_slot):
        return False

    # Bound every loop by its own section before reading records.
    for name, count, stride in (("input_table", in_cnt, 116), ("output_table", out_cnt, 116),
                                ("layer_table", layer_cnt, 76)):
        if not count or count * stride > secs[name][1]:
            print(f"{name}: FAIL (invalid record count {count})")
            return False

    def dump_io(label, off, cnt):
        for idx in range(cnt):
            p = off + idx * 116
            dim_cnt = struct.unpack_from("<I", data, p)[0]
            dims = struct.unpack_from("<6I", data, p + 4)
            dfmt, dtype, qfmt, fpos, scale, zp = struct.unpack_from("<3Iif i", data, p + 0x1C)
            name = data[p + 0x34 : p + 0x74].split(b"\x00", 1)[0].decode("ascii", errors="replace")
            print(f"  {label}[{idx}]: name={name!r} dim_cnt={dim_cnt} dims={list(dims[:dim_cnt])} fmt={dfmt} quan={qfmt} scale={scale:.6f} zp={zp}")

    dump_io("input", secs["input_table"][0], in_cnt)
    dump_io("output", secs["output_table"][0], out_cnt)

    l_off, l_sz = secs["layer_table"]
    print(f"layers (first 6 of {layer_cnt}):")
    for idx in range(min(layer_cnt, 6)):
        p = l_off + idx * 76
        lname = data[p : p + 64].split(b"\x00", 1)[0].decode("ascii", errors="replace")
        lid, lcnt, luid = struct.unpack_from("<3I", data, p + 64)
        print(f"  layer[{idx}]: id={lid} uid={luid} name={lname}")

    # Operation table: unit type per op (1 = SH shader, 2 = NN (indexes the 128-B nn_op_data entries), 3 = TP (192-B
    # tp_op_data entries); 0xFFFF / 0xFFFE = init / end markers).
    # The NV12 preproc and the nearest-resize layers only exist as SH ops (stock 2nd slot: 3 SH). The TIM-VX
    # CompileToBinary bridge on the x86 simulator writes those ops as all-zero entries: VerifyGraph passes,
    # the .nb looks fine above, but the graph has no input conversion and no upsampling.
    o_off, o_sz = secs["operation_table"]
    ent = o_sz // op_cnt if op_cnt else 0
    # TIM-VX and Acuity encode different operation record widths.
    if ent in (24, 28) and o_sz == ent * op_cnt:
        types = [struct.unpack_from("<I", data, o_off + i * ent)[0] for i in range(op_cnt)]
        zero = sum(1 for i in range(op_cnt) if not any(data[o_off + i * ent: o_off + (i + 1) * ent]))
        n_sh, n_nn, n_tp = types.count(1), types.count(2), types.count(3)
        has_sh_layer = any(data[l_off + i * 76: l_off + i * 76 + 64].startswith(b"com.vivantecorp.extension") for i in range(layer_cnt))
        ok = zero == 0 and (n_sh > 0 or not has_sh_layer)
        print(f"ops by unit ({ent} B entries): SH={n_sh} NN={n_nn} TP={n_tp} empty={zero} ->",
              "PASS" if ok else "FAIL (shader ops missing / empty op entries: not deployable)")
        return ok
    print(f"ops by unit: FAIL (operation_table size {o_sz}, op count {op_cnt})")
    return False

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"Usage: {Path(sys.argv[0]).name} <network.nb>", file=sys.stderr)
        sys.exit(2)
    try:
        valid = parse_vpmn(sys.argv[1])
    except (OSError, struct.error) as exc:
        print(f"validation: FAIL - {exc}", file=sys.stderr)
        sys.exit(1)
    sys.exit(0 if valid else 1)
