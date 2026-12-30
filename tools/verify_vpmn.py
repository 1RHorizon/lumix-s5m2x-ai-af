import argparse
import math
import struct
import sys
from pathlib import Path

VPMN_UINT8 = 0


def parse_vpmn(path, *, human_slot=False):
    data = Path(path).read_bytes()
    size = len(data)
    if size < 0x200:
        print(f"=== VPMN Report: {path} ({size:,} B / slot limit 1,441,792 B) ===")
        print(f"header     : FAIL (file too small: {size} B < 512 B)")
        return False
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
    valid_version = version in (0x00010014, 0x0001000E)
    valid_target = hw_target == 0x84
    valid_feat_db = (version != 0x00010014) or (feat_db == 0x23)
    fits_slot = size <= 0x160000
    print(f"magic      : {magic!r} -> {'PASS' if valid_magic else 'FAIL'}")
    print(f"version    : 0x{version:08X}  (supported: 0x00010014 / 0x0001000E -> {'PASS' if valid_version else 'FAIL'})")
    print(f"hw_target  : 0x{hw_target:02X}        (camera req: 0x84       -> {'PASS' if valid_target else 'FAIL'})")
    print(f"network    : {net_name}")
    print(
        f"counts     : layers={layer_cnt}, ops={op_cnt}, inputs={in_cnt}, outputs={out_cnt}, "
        f"feat_db=0x{feat_db:X} -> {'PASS' if valid_feat_db else 'FAIL (expected 0x23 for 0x00010014)'}"
    )
    print(f"memory     : pool.size={pool_size:,}, vip_sram.size={vip_size:,}")

    print("slot fit (<=0x160000):", "PASS" if fits_slot else "FAIL (exceeds 1.44 MB)")
    oob = [name for name, (off, length) in secs.items() if off + length > size]
    print("section bounds:", "ALL PASS" if not oob else f"FAIL OOB: {oob}")
    if oob or not (valid_magic and valid_version and valid_target and valid_feat_db and fits_slot):
        return False

    # Bound every loop by its own section before reading records.
    for name, count, stride in (("input_table", in_cnt, 116), ("output_table", out_cnt, 116),
                                ("layer_table", layer_cnt, 76)):
        if not count or count * stride > secs[name][1]:
            print(f"{name}: FAIL (invalid record count {count})")
            return False

    def dump_io(label, off, cnt):
        items = []
        for idx in range(cnt):
            p = off + idx * 116
            dim_cnt = struct.unpack_from("<I", data, p)[0]
            if not 1 <= dim_cnt <= 6:
                raise ValueError(f"{label}[{idx}] has invalid rank {dim_cnt}")
            dims = struct.unpack_from("<6I", data, p + 4)[:dim_cnt]
            dfmt, dtype, qfmt, fpos, scale, zp = struct.unpack_from("<3Iif i", data, p + 0x1C)
            name = data[p + 0x34 : p + 0x74].split(b"\x00", 1)[0].decode("ascii", errors="replace")
            print(f"  {label}[{idx}]: name={name!r} dim_cnt={dim_cnt} dims={dims} fmt={dfmt} dtype={dtype} quan={qfmt} scale={scale:.6f} zp={zp}")
            items.append((dims, dtype, qfmt, scale, zp))
        return items

    inputs = dump_io("input", secs["input_table"][0], in_cnt)
    outputs = dump_io("output", secs["output_table"][0], out_cnt)

    io_ok = (
        len(inputs) == 2
        and inputs[0][0][:2] == (320, 256)
        and inputs[1][0][:2] == (320, 128)
        and len(outputs) == 1
        and len(outputs[0][0]) >= 2
        and outputs[0][0][0] in (7, 8, 9)
        and outputs[0][0][1] == 1680
        and outputs[0][2] == 2
    )
    contract = "NV12 320x256+320x128 -> [7|8|9,1680] affine"
    if human_slot:
        contract = "human slot: raw u8 NV12 [320,256,1,1]+[320,128,1,1] -> [7,1680,1] u8 affine"
        io_ok = (
            inputs == [((320, 256, 1, 1), VPMN_UINT8, 0, 1.0, 0), ((320, 128, 1, 1), VPMN_UINT8, 0, 1.0, 0)]
            and len(outputs) == 1
            and outputs[0][:3] == ((7, 1680, 1), VPMN_UINT8, 2)
            and math.isfinite(outputs[0][3]) and outputs[0][3] > 0
            and 0 <= outputs[0][4] <= 255
        )
    print(f"io contract ({contract}):", "PASS" if io_ok else "FAIL")

    l_off, l_sz = secs["layer_table"]
    print(f"layers (first 6 of {layer_cnt}):")
    layer0_name = ""
    for idx in range(min(layer_cnt, 6)):
        p = l_off + idx * 76
        lname = data[p : p + 64].split(b"\x00", 1)[0].decode("ascii", errors="replace")
        if idx == 0:
            layer0_name = lname
        lid, lcnt, luid = struct.unpack_from("<3I", data, p + 64)
        print(f"  layer[{idx}]: id={lid} uid={luid} name={lname}")
    nv12_ok = "nv12" in layer0_name.lower()
    print(f"layer[0] NV12 preprocess ({layer0_name!r}):", "PASS" if nv12_ok else "FAIL")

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
        ops_ok = zero == 0 and n_sh > 0
        print(f"ops by unit ({ent} B entries): SH={n_sh} NN={n_nn} TP={n_tp} empty={zero} ->",
              "PASS" if ops_ok else "FAIL (shader ops missing / empty op entries: not deployable)")
        return io_ok and nv12_ok and ops_ok
    print(f"ops by unit: FAIL (operation_table size {o_sz}, op count {op_cnt})")
    return False

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify a VPMN network binary")
    parser.add_argument("network", metavar="network.nb")
    parser.add_argument("--human-slot", action="store_true", help="require the hm_d_nw_2nd NV12 and body/head tensor contract")
    args = parser.parse_args()
    try:
        valid = parse_vpmn(args.network, human_slot=args.human_slot)
    except (OSError, ValueError, struct.error) as exc:
        print(f"validation: FAIL - {exc}", file=sys.stderr)
        sys.exit(1)
    sys.exit(0 if valid else 1)
