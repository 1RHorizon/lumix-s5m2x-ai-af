import struct
import sys

def parse_vpmn(path):
    data = open(path, "rb").read()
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
    print(f"magic      : {magic!r}")
    print(f"version    : 0x{version:08X}  (camera max: 0x00010014 -> {'PASS' if version <= 0x00010014 else 'FAIL'})")
    print(f"hw_target  : 0x{hw_target:02X}        (camera req: 0x84       -> {'PASS' if hw_target == 0x84 else 'FAIL'})")
    print(f"network    : {net_name}")
    print(f"counts     : layers={layer_cnt}, ops={op_cnt}, inputs={in_cnt}, outputs={out_cnt}, feat_db=0x{feat_db:X}")
    print(f"memory     : pool.size={pool_size:,}, vip_sram.size={vip_size:,}")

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

    # First 5 layers
    l_off, l_sz = secs["layer_table"]
    print(f"layers (first 6 of {layer_cnt}):")
    for idx in range(min(layer_cnt, 6)):
        p = l_off + idx * 76
        lname = data[p : p + 64].split(b"\x00", 1)[0].decode("ascii", errors="replace")
        lid, lcnt, luid = struct.unpack_from("<3I", data, p + 64)
        print(f"  layer[{idx}]: id={lid} uid={luid} name={lname}")

    # Bounds check
    oob = [k for k, (o, s) in secs.items() if o + s > size]
    print("section bounds:", "ALL PASS" if not oob else f"OOB: {oob}")
    print("slot fit (<=0x160000):", "PASS" if size <= 0x160000 else "FAIL (exceeds 1.44 MB)")

    # Operation table: unit type per op (1 = SH shader, 2 = NN (indexes the 128-B nn_op_data entries), 3 = TP (192-B
    # tp_op_data entries); 0xFFFF / 0xFFFE = init / end markers).
    # The NV12 preproc and the nearest-resize layers only exist as SH ops (stock 2nd slot: 3 SH). The TIM-VX
    # CompileToBinary bridge on the x86 simulator writes those ops as all-zero entries: VerifyGraph passes,
    # the .nb looks fine above, but the graph has no input conversion and no upsampling.
    o_off, o_sz = secs["operation_table"]
    ent = o_sz // op_cnt if op_cnt else 0
    if ent and o_sz == ent * op_cnt:
        types = [struct.unpack_from("<I", data, o_off + i * ent)[0] for i in range(op_cnt)]
        zero = sum(1 for i in range(op_cnt) if not any(data[o_off + i * ent: o_off + (i + 1) * ent]))
        n_sh, n_nn, n_tp = types.count(1), types.count(2), types.count(3)
        has_sh_layer = any(data[l_off + i * 76: l_off + i * 76 + 64].startswith(b"com.vivantecorp.extension") for i in range(layer_cnt))
        ok = zero == 0 and (n_sh > 0 or not has_sh_layer)
        print(f"ops by unit ({ent} B entries): SH={n_sh} NN={n_nn} TP={n_tp} empty={zero} ->",
              "PASS" if ok else "FAIL (shader ops missing / empty op entries: not deployable)")
    else:
        print(f"ops by unit: operation_table size {o_sz} not a multiple of op count {op_cnt} -> UNCHECKED")

if __name__ == "__main__":
    parse_vpmn(sys.argv[1])
