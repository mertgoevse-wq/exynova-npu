#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Standalone clean-room S5E8855 NCP v26 structural emitter and ENNC v211 wrapper.

Zero external dependencies (Python 3.10+ stdlib only). Emits a structurally
valid Samsung NCP v26 binary matching Galaxy A56 (S5E8855) ABI measurements and
wraps it inside an ``ENNC`` v211 FlatBuffer ``.nnc`` container with an external
4096-byte page-aligned ``Buffer[1]`` and ``NPU_BINARY`` tensor, compatible with
``ennc_inspect.py``.

Note: S5E8855 ``cmdq isa`` microcode is proprietary (``BLK-05``); emitted
binaries are structural only (``ISA_VERIFIED = False``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
from typing import Any

NCP_MAGIC1 = 0x0C0FFEE0
NCP_MAGIC2 = 0xC0DEC0DE
NCP_HDR_VERSION = 26
NCP_HDR_SIZE = 0xC8  # 200-byte fixed header prefix

S5E8855_INTRINSIC_VERSION = 0x00000018
S5E8855_ABI_VERSION = 0x03010100

NCP_ADDR_VEC_STRIDE = 16
NCP_MEM_VEC_STRIDE = 36
NCP_GRP_VEC_STRIDE = 68
NCP_THR_VEC_STRIDE = 28
NCP_IO_VEC_STRIDE = 16
NCP_LLC_VEC_STRIDE = 16

NCP_CUCODE_ARENA_BYTES = 1048576
NCP_MIN_IMB_ARENA_BYTES = 65536
NCP_CMDQ_PACKET_BYTES = 6
NCP_CMDQ_STREAM_ALIGN = 48

ENN_NPU_BUILTIN_CODE = 1013
ENN_NPU_OPTIONS_TYPE = 127
ENNC_SCHEMA_VERSION = 211
ENNC_TARGET_HW_NPU = 4
NPU_BINARY_PAGE_ALIGN = 4096

TENSOR_TYPE_FLOAT32 = 0
TENSOR_TYPE_UINT8 = 3

ISA_VERIFIED = False
ISA_STATUS = "structural_only_blk05_closed_microcode"

S5E8855_CMDQ_OP6_CLASSES: dict[int, str] = {
    0x00: "CMDQ_NOP_OR_CTRL00",
    0x02: "CMDQ_EXEC_CTRL",
    0x04: "CMDQ_REG_WRITE",
    0x07: "CMDQ_SYNC_07",
    0x08: "CMDQ_MASK_BARRIER",
    0x0A: "CMDQ_GEOM_CTRL",
    0x12: "CMDQ_LOOP_CTRL",
    0x16: "CMDQ_STRIDE_CTRL",
    0x1A: "CMDQ_MODE_CTRL",
    0x3C: "CMDQ_TILE_DESC",
    0x3D: "CMDQ_DMA_DESC",
}


class _FlatBufferBuilder:
    """Minimal stdlib backward-growing FlatBuffer builder."""

    def __init__(self, initial_size: int = 16384) -> None:
        self._buf = bytearray(max(256, initial_size))
        self._head = len(self._buf)

    def offset(self) -> int:
        return len(self._buf) - self._head

    def _ensure(self, needed: int) -> None:
        if self._head >= needed:
            return
        extra = max(len(self._buf), needed - self._head + 4096)
        self._buf = bytearray(extra) + self._buf
        self._head += extra

    def prep(self, align_bytes: int, additional: int = 0) -> None:
        align_pad = (-((len(self._buf) - self._head) + additional)) % align_bytes
        self._ensure(align_pad + additional)
        self._head -= align_pad

    def put_bytes(self, data: bytes) -> int:
        self._ensure(len(data))
        self._head -= len(data)
        self._buf[self._head : self._head + len(data)] = data
        return self.offset()

    def put_u8(self, v: int) -> int:
        return self.put_bytes(struct.pack("<B", v))

    def put_i8(self, v: int) -> int:
        return self.put_bytes(struct.pack("<b", v))

    def put_u16(self, v: int) -> int:
        self.prep(2, 2)
        return self.put_bytes(struct.pack("<H", v))

    def put_i32(self, v: int) -> int:
        self.prep(4, 4)
        return self.put_bytes(struct.pack("<i", v))

    def put_u32(self, v: int) -> int:
        self.prep(4, 4)
        return self.put_bytes(struct.pack("<I", v))

    def put_u64(self, v: int) -> int:
        self.prep(8, 8)
        return self.put_bytes(struct.pack("<Q", v))

    def put_rel(self, target_off: int) -> int:
        self.prep(4, 4)
        cur_field_off = self.offset() + 4
        rel = cur_field_off - target_off
        if rel <= 0:
            raise ValueError(f"invalid forward FlatBuffer offset: {rel}")
        return self.put_u32(rel)

    def create_str(self, text: str) -> int:
        raw = text.encode("utf-8")
        self.prep(4, 4 + len(raw) + 1)
        self.put_u8(0)
        self.put_bytes(raw)
        return self.put_u32(len(raw))

    def create_i32_vec(self, vals: list[int]) -> int:
        self.prep(4, 4 + 4 * len(vals))
        for val in reversed(vals):
            self.put_i32(val)
        return self.put_u32(len(vals))

    def create_u8_vec(self, data: bytes, align: int = 4) -> int:
        pad = (-len(data)) % align
        self.prep(4, 4 + len(data) + pad)
        if pad:
            self.put_bytes(b"\x00" * pad)
        self.put_bytes(data)
        return self.put_u32(len(data))

    def create_off_vec(self, targets: list[int]) -> int:
        self.prep(4, 4 + 4 * len(targets))
        for tgt in reversed(targets):
            self.put_rel(tgt)
        return self.put_u32(len(targets))

    def finish_table(self, vtable_slots: list[tuple[int, int]], body_start_off: int) -> int:
        self.prep(4, 0)
        table_body_len = self.offset() - body_start_off
        total_table_len = 4 + table_body_len
        pad = (-total_table_len) % 4
        if pad:
            self.put_bytes(b"\x00" * pad)
            total_table_len += pad
        table_off = self.offset() + 4
        vt_entries = [0] * (max((idx for idx, _ in vtable_slots), default=-1) + 1)
        for idx, field_off in vtable_slots:
            vt_entries[idx] = table_off - field_off
        self.put_u32(0)
        soffset_from_end = self.offset()
        vt_size = 4 + 2 * len(vt_entries)
        for vo in reversed(vt_entries):
            self.put_u16(vo)
        self.put_u16(total_table_len)
        self.put_u16(vt_size)
        vt_from_end = self.offset()
        soffset_idx = len(self._buf) - soffset_from_end
        struct.pack_into("<i", self._buf, soffset_idx, vt_from_end - soffset_from_end)
        self.prep(4, 0)
        return table_off

    def finish(self, root_off: int, magic: bytes) -> bytes:
        if len(magic) != 4:
            raise ValueError("FlatBuffer file identifier must be 4 bytes")
        self.prep(4, 8)
        self.put_bytes(magic)
        rel_root = (self.offset() + 4) - root_off
        self.put_u32(rel_root)
        return bytes(self._buf[self._head :])


def _align_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def _pad16(buf: bytearray) -> None:
    rem = len(buf) % 16
    if rem:
        buf.extend(b"\x00" * (16 - rem))


def _align4(buf: bytearray) -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(b"\x00" * (4 - rem))


def _shape_elems(shape: list[int] | tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= max(1, int(d))
    return n


def _normalize_nhwc_dims(shape: list[int] | tuple[int, ...]) -> tuple[int, int, int, int]:
    dims = [max(1, int(d)) for d in shape]
    if not dims:
        return (1, 1, 1, 1)
    if len(dims) == 1:
        return (1, 1, 1, dims[0])
    if len(dims) == 2:
        return (dims[0], 1, 1, dims[1])
    if len(dims) == 3:
        return (dims[0], 1, dims[1], dims[2])
    n, d1, d2, d3 = dims[-4], dims[-3], dims[-2], dims[-1]
    if d2 > 1 and d3 > 1 and d1 < d2:
        return (n, d2, d3, d1)
    return (n, d1, d2, d3)


def decode_s5e8855_cmdq_stream(body: bytes) -> list[dict[str, Any]]:
    """Clean-room disassembler for S5E8855 48-bit (6-byte <HI) cmdq instruction packets."""
    if len(body) % NCP_CMDQ_PACKET_BYTES != 0:
        raise ValueError(
            f"S5E8855 cmdq stream length {len(body)} is not a multiple of {NCP_CMDQ_PACKET_BYTES} bytes"
        )
    packets: list[dict[str, Any]] = []
    for off in range(0, len(body), NCP_CMDQ_PACKET_BYTES):
        hdr16, arg32 = struct.unpack_from("<HI", body, off)
        op6 = hdr16 & 0x3F
        low8 = hdr16 & 0xFF
        sub_idx = (hdr16 >> 6) & 0x1F
        unit = (hdr16 >> 11) & 0x1F
        is_nop = hdr16 == 0 and arg32 == 0
        if is_nop:
            op_class = "NOP_PAD"
        elif op6 == 0x04:
            op_class = f"REG_WRITE_{low8:02X}"
        else:
            op_class = S5E8855_CMDQ_OP6_CLASSES.get(op6, f"OP6_0x{op6:02X}")
        packets.append(
            {
                "offset": off,
                "hdr16": hdr16,
                "arg32": arg32,
                "op6": op6,
                "low8": low8,
                "sub_idx": sub_idx,
                "unit": unit,
                "opcode_class": op_class,
                "is_nop": is_nop,
                "is_reg_write_04_44_84_c4": op6 == 0x04,
            }
        )
    return packets


def encode_s5e8855_cmdq_nop_stream(
    num_packets: int = 8,
    include_framing_header: bool = False,
) -> bytes:
    """Emit a clean-room 48-byte-aligned S5E8855 48-bit cmdq NOP/framing stream."""
    target_pkts = max(8, _align_up(max(1, int(num_packets)), 8))
    buf = bytearray()
    if include_framing_header:
        for hdr16 in (0x0044, 0x0084, 0x00C4):
            buf.extend(struct.pack("<HI", hdr16, 0))
    while len(buf) < target_pkts * NCP_CMDQ_PACKET_BYTES:
        buf.extend(struct.pack("<HI", 0, 0))
    return bytes(buf)


def build_ncp_v26_binary(
    model_name: str = "exynova_npu",
    input_shapes: list[list[int]] | None = None,
    output_shapes: list[list[int]] | None = None,
    group_op_counts: list[int] | None = None,
    tensor_sizes: list[int] | None = None,
    intrinsic_ver: int = S5E8855_INTRINSIC_VERSION,
    abi_ver: int = S5E8855_ABI_VERSION,
    body_bytes: bytes | None = None,
    weight_bytes: bytes = b"",
) -> tuple[bytes, dict[str, Any]]:
    """Emit a clean-room structural NCP v26 binary matching S5E8855 kernel invariants."""
    clean_name = (model_name or "exynova_npu").strip() or "exynova_npu"
    name_bytes = clean_name.encode("ascii", "replace")[:19].ljust(20, b"\x00")
    decoded_name = name_bytes.split(b"\x00", 1)[0].decode("ascii", "replace")

    in_shapes = [list(s) for s in input_shapes] if input_shapes else [[1, 1, 1, 64]]
    out_shapes = [list(s) for s in output_shapes] if output_shapes else [[1, 1, 1, 64]]
    t_sizes = [max(4, int(sz)) for sz in tensor_sizes] if tensor_sizes else []

    in_bytes = sum(_shape_elems(s) * 4 for s in in_shapes)
    out_bytes = sum(_shape_elems(s) * 4 for s in out_shapes)
    in_n, in_h, in_w, in_c = _normalize_nhwc_dims(in_shapes[0])
    out_n, out_h, out_w, out_c = _normalize_nhwc_dims(out_shapes[0])
    arena_bytes = max(NCP_MIN_IMB_ARENA_BYTES, sum(t_sizes))

    raw_body = encode_s5e8855_cmdq_nop_stream() if body_bytes is None else bytes(body_bytes)
    if len(raw_body) % NCP_CMDQ_STREAM_ALIGN != 0:
        pad_body = _align_up(max(NCP_CMDQ_STREAM_ALIGN, len(raw_body)), NCP_CMDQ_STREAM_ALIGN) - len(raw_body)
        raw_body = raw_body + (b"\x00" * pad_body)
    body_size = len(raw_body)

    w_bytes = bytes(weight_bytes)
    weight_len = len(w_bytes)

    addr_vec_cnt = 9
    mem_vec_cnt = 9
    grp_vec_cnt = 1
    thr_vec_cnt = 1
    llc_vec_cnt = 1
    addr_vec_off = NCP_HDR_SIZE
    mem_vec_off = addr_vec_off + addr_vec_cnt * NCP_ADDR_VEC_STRIDE
    pwrest_vec_off = 0
    pwrest_vec_cnt = 0
    intr_vec_off = mem_vec_off + mem_vec_cnt * NCP_MEM_VEC_STRIDE
    intr_vec_cnt = 0
    grp_vec_off = intr_vec_off
    thr_vec_off = grp_vec_off + grp_vec_cnt * NCP_GRP_VEC_STRIDE
    llc_vec_off = thr_vec_off + thr_vec_cnt * NCP_THR_VEC_STRIDE
    hdr_size = _align_up(llc_vec_off + llc_vec_cnt * NCP_LLC_VEC_STRIDE, 16)
    body_ver = 0
    body_off = hdr_size
    io_vec_off = body_off
    io_vec_cnt = 0

    weight_offset_4k = _align_up(hdr_size + body_size, NPU_BINARY_PAGE_ALIGN)
    total_ncp_len = weight_offset_4k + weight_len if weight_len > 0 else weight_offset_4k

    comp_kops = 0
    io_kb = max(1, (in_bytes + out_bytes + weight_len + arena_bytes) // 1024)
    workload_cycles = 1

    payload = bytearray(NCP_HDR_SIZE)

    addr_entries = [
        (0, 0, 0, NCP_CUCODE_ARENA_BYTES),
        (1, 0, 0, 0),
        (2, 0, 0, 0),
        (3, 0, 0, 0),
        (4, 0, 0, 0),
        (5, 0, 0, in_bytes),
        (6, weight_offset_4k, 0, weight_len),
        (7, 0, 0, arena_bytes),
        (8, 0, 0, out_bytes),
    ]
    for idx, moff, aflags, sz in addr_entries:
        payload.extend(struct.pack("<4I", idx, moff, aflags, sz))

    mem_entries = [
        (3, 0, 0, 0, 0, 0, 0, 0, 0),
        (4, 0, 0, 0, 0, 0, 0, 0, 1),
        (5, 0, 0, 0, 0, 0, 0, 0, 2),
        (6, 0, 0, 0, 0, 0, 0, 0, 3),
        (6, 0, 0, 0, 0, 0, 0, 0, 4),
        (0, in_n, in_h, in_w, in_c, 0, 0, 64, 5),
        (7, 1, 1, 1, 1, 1, 1, 0, 6),
        (2, 1, 1, 1, 1, 1, 1, 1, 7),
        (1, out_n, out_h, out_w, out_c, 0, 0, 192, 8),
    ]
    for entry in mem_entries:
        payload.extend(struct.pack("<9I", *entry))

    payload.extend(
        struct.pack(
            "<17I",
            0, 0, 1, body_size, 0, 0, 1, 0, 0, 0, 0, 0, 0, body_size, 0, 0, body_size,
        )
    )
    payload.extend(struct.pack("<7I", 0, 0, 8, 0, 0, 0, 0))
    payload.extend(struct.pack("<4I", 0, 0, 524288, 128))
    _pad16(payload)

    payload.extend(raw_body)
    if len(payload) < weight_offset_4k:
        payload.extend(b"\x00" * (weight_offset_4k - len(payload)))
    if weight_len > 0:
        payload.extend(w_bytes)

    rq_vec_off = len(payload)
    rq_vec_sz = 0
    unique_id = 0

    struct.pack_into(
        "<5I20s29I",
        payload,
        0,
        NCP_MAGIC1,
        NCP_HDR_VERSION,
        hdr_size,
        int(intrinsic_ver),
        int(abi_ver),
        name_bytes,
        0,  # priority
        0,  # flags
        0,  # periodicity
        workload_cycles,
        comp_kops,
        io_kb,
        addr_vec_off,
        addr_vec_cnt,
        mem_vec_off,
        mem_vec_cnt,
        pwrest_vec_off,
        pwrest_vec_cnt,
        intr_vec_off,
        intr_vec_cnt,
        grp_vec_off,
        grp_vec_cnt,
        thr_vec_off,
        thr_vec_cnt,
        body_ver,
        body_off,
        body_size,
        io_vec_off,
        io_vec_cnt,
        rq_vec_off,
        rq_vec_sz,
        unique_id,
        llc_vec_off,
        llc_vec_cnt,
        0,  # fence_flag
    )
    struct.pack_into("<I", payload, 0xC4, NCP_MAGIC2)

    ncp_bytes = bytes(payload)
    meta: dict[str, Any] = {
        "magic1": f"0x{NCP_MAGIC1:08x}",
        "magic2": f"0x{NCP_MAGIC2:08x}",
        "magic2_valid": True,
        "hdr_version": NCP_HDR_VERSION,
        "hdr_size": hdr_size,
        "base_hdr_size": NCP_HDR_SIZE,
        "intrinsic_version": f"0x{int(intrinsic_ver):08x}",
        "abi_version": f"0x{int(abi_ver):08x}",
        "model_name": decoded_name,
        "buffer_size": len(ncp_bytes),
        "sha256": hashlib.sha256(ncp_bytes).hexdigest(),
        "isa_verified": ISA_VERIFIED,
        "isa_status": ISA_STATUS,
        "layout_v26_matched": True,
        "input_shapes": in_shapes,
        "output_shapes": out_shapes,
        "body_version": body_ver,
        "body_offset": body_off,
        "body_size": body_size,
        "weight_offset": weight_offset_4k,
        "weight_bytes": weight_len,
        "rq_vec_offset": rq_vec_off,
        "rq_vec_size": rq_vec_sz,
        "unique_id": unique_id,
        "vectors": {
            "address": {"offset": addr_vec_off, "count": addr_vec_cnt, "stride": NCP_ADDR_VEC_STRIDE},
            "memory": {"offset": mem_vec_off, "count": mem_vec_cnt, "stride": NCP_MEM_VEC_STRIDE},
            "pwrest": {"offset": pwrest_vec_off, "count": pwrest_vec_cnt, "stride": 0},
            "interruption": {"offset": intr_vec_off, "count": intr_vec_cnt, "stride": 0},
            "group": {"offset": grp_vec_off, "count": grp_vec_cnt, "stride": NCP_GRP_VEC_STRIDE},
            "thread": {"offset": thr_vec_off, "count": thr_vec_cnt, "stride": NCP_THR_VEC_STRIDE},
            "io": {"offset": io_vec_off, "count": io_vec_cnt, "stride": NCP_IO_VEC_STRIDE},
            "llc": {"offset": llc_vec_off, "count": llc_vec_cnt, "stride": NCP_LLC_VEC_STRIDE},
        },
    }
    return ncp_bytes, meta


def _build_flexbuffer_map(kv: dict[str, str | int | bool]) -> bytes:
    """Build a FlatBuffers FlexBuffer root Map (byte_width=4) matching ennc_inspect.py."""
    items = sorted(kv.items(), key=lambda pair: pair[0])
    buf = bytearray()
    key_offsets: list[int] = []
    val_offsets: list[int] = []

    for key, _val in items:
        key_offsets.append(len(buf))
        buf.extend(key.encode("utf-8") + b"\x00")
    _align4(buf)

    for _key, val in items:
        if isinstance(val, str):
            raw = val.encode("utf-8")
            buf.extend(struct.pack("<I", len(raw)))
            val_offsets.append(len(buf))
            buf.extend(raw + b"\x00")
            _align4(buf)
        else:
            val_offsets.append(0)

    _align4(buf)
    buf.extend(struct.pack("<I", len(items)))
    keys_vec = len(buf)
    for koff in key_offsets:
        krel = len(buf) - koff
        buf.extend(struct.pack("<I", krel))

    keys_rel = len(buf) - keys_vec
    buf.extend(struct.pack("<III", keys_rel, 4, len(items)))

    map_start = len(buf)
    packed_types: list[int] = []
    for idx, (_key, val) in enumerate(items):
        if isinstance(val, bool):
            packed_types.append((26 << 2) | 2)
            buf.extend(struct.pack("<I", 1 if val else 0))
        elif isinstance(val, int):
            packed_types.append((1 << 2) | 2)
            buf.extend(struct.pack("<i", val))
        else:
            packed_types.append((5 << 2) | 2)
            vrel = len(buf) - val_offsets[idx]
            buf.extend(struct.pack("<I", vrel))

    buf.extend(bytes(packed_types))
    root_off = len(buf)
    buf.extend(struct.pack("<I", root_off - map_start))
    buf.extend(bytes([(9 << 2) | 2, 4]))
    return bytes(buf)


def wrap_ncp_v26_in_ennc(
    ncp_bytes: bytes,
    model_name: str = "exynova_npu",
    input_shapes: list[list[int]] | None = None,
    output_shapes: list[list[int]] | None = None,
    out_path: str | Path | None = None,
) -> bytes:
    """Wrap raw NCP v26 bytes in an ENNC v211 container with external 4096-aligned Buffer[1]."""
    if len(ncp_bytes) < NCP_HDR_SIZE:
        raise ValueError(f"ncp_bytes too small ({len(ncp_bytes)} < {NCP_HDR_SIZE})")
    clean_name = (model_name or "exynova_npu").strip() or "exynova_npu"
    in_shapes = [list(s) for s in input_shapes] if input_shapes else [[1, 1, 1, 64]]
    out_shapes = [list(s) for s in output_shapes] if output_shapes else [[1, 1, 1, 64]]
    binary_tensor_name = "NPU_BINARY"
    binary_file_name = f"{clean_name}_ncp.bin"

    fb = _FlatBufferBuilder(initial_size=16384)

    # 1. Buffers: [0] empty activation buffer, [1] external 4096-aligned NCP v26 payload (+1 trailing NUL)
    b0_start = fb.offset()
    b0 = fb.finish_table([], b0_start)

    b1_start = fb.offset()
    f_b1_size = fb.put_u64(len(ncp_bytes) + 1)
    f_b1_offset = fb.put_u64(0)
    b1 = fb.finish_table([(1, f_b1_offset), (2, f_b1_size)], b1_start)
    bvec = fb.create_off_vec([b0, b1])

    # 2. OperatorCode: ENN_NPU (1013)
    oc_start = fb.offset()
    f_bcode = fb.put_i32(ENN_NPU_BUILTIN_CODE)
    f_ver = fb.put_i32(1)
    f_dep = fb.put_i8(127)
    oc0 = fb.finish_table([(0, f_dep), (2, f_ver), (3, f_bcode)], oc_start)
    ocvec = fb.create_off_vec([oc0])

    # 3. Tensors: inputs..., outputs..., NPU_BINARY
    tensor_defs: list[tuple[str, list[int], int, int]] = []
    for idx, shape in enumerate(in_shapes):
        tensor_defs.append((f"input_{idx}", [max(1, int(d)) for d in shape], TENSOR_TYPE_FLOAT32, 0))
    for idx, shape in enumerate(out_shapes):
        tensor_defs.append((f"output_{idx}", [max(1, int(d)) for d in shape], TENSOR_TYPE_FLOAT32, 0))
    ncp_tensor_idx = len(tensor_defs)
    tensor_defs.append((binary_tensor_name, [len(ncp_bytes)], TENSOR_TYPE_UINT8, 1))

    t_offs: list[int] = []
    for tname, tshape, ttype, buf_idx in tensor_defs:
        name_off = fb.create_str(tname)
        shape_off = fb.create_i32_vec(tshape)
        t_start = fb.offset()
        f_name = fb.put_rel(name_off)
        f_buf = fb.put_u32(buf_idx)
        f_type = fb.put_u8(ttype)
        f_shape = fb.put_rel(shape_off)
        t_offs.append(fb.finish_table([(0, f_shape), (1, f_type), (2, f_buf), (3, f_name)], t_start))
    tvec = fb.create_off_vec(t_offs)

    sg_in_indices = list(range(len(in_shapes)))
    sg_out_indices = list(range(len(in_shapes), len(in_shapes) + len(out_shapes)))
    op_in_indices = sg_in_indices + [ncp_tensor_idx]
    op_out_indices = sg_out_indices

    sg_in_off = fb.create_i32_vec(sg_in_indices)
    sg_out_off = fb.create_i32_vec(sg_out_indices)
    op_in_off = fb.create_i32_vec(op_in_indices)
    op_out_off = fb.create_i32_vec(op_out_indices)

    # 4. ENN_NPUOptions (builtin_options_type = 127)
    flex_bytes = _build_flexbuffer_map(
        {
            "SOC_TYPE": "S5E8855",
            "NCP_VERSION": str(NCP_HDR_VERSION),
            "NPUC_VERSION": "ExyNova-Structural-0.1",
            "NAME": clean_name,
            "ISA_VERIFIED": ISA_VERIFIED,
            "ISA_STATUS": ISA_STATUS,
        }
    )
    flex_vec_off = fb.create_u8_vec(flex_bytes, align=4)
    bin_name_off = fb.create_str(binary_file_name)
    bopt_start = fb.offset()
    f_bin_name = fb.put_rel(bin_name_off)
    f_flex = fb.put_rel(flex_vec_off)
    bopt_off = fb.finish_table([(0, f_flex), (1, f_bin_name)], bopt_start)

    # 5. Operator (slot 9 = target_hw = 4 -> NpuUserDriver)
    op_start = fb.offset()
    f_op_thw = fb.put_i8(ENNC_TARGET_HW_NPU)
    f_bopt = fb.put_rel(bopt_off)
    f_bopt_type = fb.put_u8(ENN_NPU_OPTIONS_TYPE)
    f_op_out = fb.put_rel(op_out_off)
    f_op_in = fb.put_rel(op_in_off)
    f_op_idx = fb.put_u32(0)
    op0 = fb.finish_table(
        [(0, f_op_idx), (1, f_op_in), (2, f_op_out), (3, f_bopt_type), (4, f_bopt), (9, f_op_thw)],
        op_start,
    )
    opvec = fb.create_off_vec([op0])

    # 6. SubGraph
    sg_name_off = fb.create_str(clean_name)
    sg_start = fb.offset()
    f_sg_name = fb.put_rel(sg_name_off)
    f_sg_ops = fb.put_rel(opvec)
    f_sg_out = fb.put_rel(sg_out_off)
    f_sg_in = fb.put_rel(sg_in_off)
    f_sg_tensors = fb.put_rel(tvec)
    sg0 = fb.finish_table(
        [(0, f_sg_tensors), (1, f_sg_in), (2, f_sg_out), (3, f_sg_ops), (4, f_sg_name)],
        sg_start,
    )
    sgvec = fb.create_off_vec([sg0])

    # 7. Root Model
    desc_off = fb.create_str(
        f"ExyNova NCP v26 structural ENNC ({clean_name}; isa_verified={ISA_VERIFIED}, {ISA_STATUS})"
    )
    root_start = fb.offset()
    f_bufs = fb.put_rel(bvec)
    f_desc = fb.put_rel(desc_off)
    f_sgs = fb.put_rel(sgvec)
    f_ocs = fb.put_rel(ocvec)
    f_mver = fb.put_u32(ENNC_SCHEMA_VERSION)
    root_off = fb.finish_table(
        [(0, f_mver), (1, f_ocs), (2, f_sgs), (3, f_desc), (4, f_bufs)],
        root_start,
    )

    fb_bytes = bytearray(fb.finish(root_off, b"ENNC"))
    ncp_file_offset = (len(fb_bytes) + NPU_BINARY_PAGE_ALIGN - 1) & ~(NPU_BINARY_PAGE_ALIGN - 1)
    pad_len = ncp_file_offset - len(fb_bytes)
    struct.pack_into("<Q", fb_bytes, len(fb_bytes) - f_b1_offset, ncp_file_offset)
    ennc_bytes = bytes(fb_bytes) + (b"\x00" * pad_len) + ncp_bytes + b"\x00"

    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(ennc_bytes)
    return ennc_bytes


def emit_ncp_v26_nnc(
    out_nnc_path: str | Path,
    model_name: str = "exynova_npu",
    input_shapes: list[list[int]] | None = None,
    output_shapes: list[list[int]] | None = None,
    group_op_counts: list[int] | None = None,
    out_ncp_path: str | Path | None = None,
) -> dict[str, Any]:
    """Emit a standalone structural NCP v26 binary and ENNC v211 .nnc container."""
    ncp_bytes, ncp_meta = build_ncp_v26_binary(
        model_name=model_name,
        input_shapes=input_shapes,
        output_shapes=output_shapes,
        group_op_counts=group_op_counts,
    )
    if out_ncp_path is not None:
        ncp_out = Path(out_ncp_path)
        ncp_out.parent.mkdir(parents=True, exist_ok=True)
        ncp_out.write_bytes(ncp_bytes)

    ennc_out = Path(out_nnc_path)
    ennc_bytes = wrap_ncp_v26_in_ennc(
        ncp_bytes,
        model_name=ncp_meta["model_name"],
        input_shapes=ncp_meta["input_shapes"],
        output_shapes=ncp_meta["output_shapes"],
        out_path=ennc_out,
    )
    return {
        "ok": True,
        "nnc_path": str(ennc_out),
        "nnc_bytes": len(ennc_bytes),
        "nnc_sha256": hashlib.sha256(ennc_bytes).hexdigest(),
        "ncp_path": str(out_ncp_path) if out_ncp_path is not None else None,
        "ncp_bytes": len(ncp_bytes),
        "ncp_sha256": ncp_meta["sha256"],
        "isa_verified": ISA_VERIFIED,
        "isa_status": ISA_STATUS,
        "ncp": ncp_meta,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Emit a clean-room structural S5E8855 NCP v26 + ENNC v211 .nnc container."
    )
    parser.add_argument("output", help="Output .nnc path.")
    parser.add_argument("--name", default="exynova_npu", help="Model name.")
    parser.add_argument("--ncp-out", default=None, help="Optional raw .ncp output path.")
    parser.add_argument("--json", action="store_true", help="Print JSON summary.")
    args = parser.parse_args(argv)

    res = emit_ncp_v26_nnc(args.output, model_name=args.name, out_ncp_path=args.ncp_out)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"Wrote {res['nnc_path']} ({res['nnc_bytes']} B, ncp={res['ncp_bytes']} B, "
            f"isa_verified={res['isa_verified']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
