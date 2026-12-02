"""Tests for the standalone clean-room S5E8855 NCP v26 emitter and ENNC v211 wrapper."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ennc_inspect import parse_ncp_header, parse_nnc  # noqa: E402
from model_to_nnc import validate_and_inspect_model  # noqa: E402
from ncp_v26_emitter import (  # noqa: E402
    ISA_STATUS,
    NCP_ADDR_VEC_STRIDE,
    NCP_GRP_VEC_STRIDE,
    NCP_HDR_SIZE,
    NCP_IO_VEC_STRIDE,
    NCP_LLC_VEC_STRIDE,
    NCP_MEM_VEC_STRIDE,
    NCP_THR_VEC_STRIDE,
    S5E8855_ABI_VERSION,
    S5E8855_INTRINSIC_VERSION,
    build_ncp_v26_binary,
    emit_ncp_v26_nnc,
    wrap_ncp_v26_in_ennc,
)


class StandaloneNcpV26EmitterTests(unittest.TestCase):
    def test_s5e8855_abi_header_and_vector_strides(self) -> None:
        ncp_bytes, meta = build_ncp_v26_binary(
            model_name="s5e8855_probe",
            input_shapes=[[1, 4, 288, 288]],
            output_shapes=[[1, 2, 288, 288]],
            group_op_counts=[2, 3],
        )
        self.assertGreater(len(ncp_bytes), NCP_HDR_SIZE)
        self.assertEqual(meta["hdr_size"], meta["body_offset"])
        self.assertEqual(meta["intrinsic_version"], f"0x{S5E8855_INTRINSIC_VERSION:08x}")
        self.assertEqual(meta["abi_version"], f"0x{S5E8855_ABI_VERSION:08x}")
        self.assertEqual(meta["body_version"], 0)
        self.assertEqual(meta["unique_id"], 0)
        self.assertEqual(meta["rq_vec_size"], 0)
        self.assertEqual(meta["rq_vec_offset"], len(ncp_bytes))
        self.assertIs(meta["isa_verified"], False)
        self.assertEqual(meta["isa_status"], ISA_STATUS)
        self.assertIs(meta["layout_v26_matched"], True)

        vecs = meta["vectors"]
        self.assertEqual(vecs["address"]["offset"], 0xC8)
        self.assertEqual(vecs["address"]["count"], 9)
        self.assertEqual(vecs["address"]["stride"], NCP_ADDR_VEC_STRIDE)
        self.assertEqual(vecs["memory"]["count"], 9)
        self.assertEqual(vecs["memory"]["stride"], NCP_MEM_VEC_STRIDE)
        self.assertEqual(vecs["group"]["count"], 1)
        self.assertEqual(vecs["group"]["stride"], NCP_GRP_VEC_STRIDE)
        self.assertEqual(vecs["thread"]["count"], 1)
        self.assertEqual(vecs["thread"]["stride"], NCP_THR_VEC_STRIDE)
        self.assertEqual(vecs["io"]["count"], 0)
        self.assertEqual(vecs["io"]["offset"], meta["body_offset"])
        self.assertEqual(vecs["io"]["stride"], NCP_IO_VEC_STRIDE)
        self.assertEqual(vecs["llc"]["count"], 1)
        self.assertEqual(vecs["llc"]["stride"], NCP_LLC_VEC_STRIDE)
        self.assertEqual(vecs["memory"]["offset"] - vecs["address"]["offset"], 9 * 16)
        self.assertEqual(vecs["group"]["offset"] - vecs["memory"]["offset"], 9 * 36)
        self.assertEqual(vecs["thread"]["offset"] - vecs["group"]["offset"], 1 * 68)
        self.assertEqual(vecs["llc"]["offset"] - vecs["thread"]["offset"], 1 * 28)
        self.assertEqual(meta["body_offset"] % 16, 0)
        self.assertGreaterEqual(meta["body_offset"] - vecs["llc"]["offset"], 1 * 16)

        parsed = parse_ncp_header(ncp_bytes, 0, len(ncp_bytes))
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertTrue(parsed["magic2_valid"])
        self.assertEqual(parsed["hdr_version"], 26)
        self.assertEqual(parsed["hdr_size"], parsed["body_offset"])
        self.assertEqual(parsed["intrinsic_version"], "0x00000018")
        self.assertEqual(parsed["abi_version"], "0x03010100")
        self.assertEqual(parsed["body_version"], 0)
        self.assertEqual(parsed["unique_id"], 0)

    def test_external_page_aligned_ennc_v211_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_nnc = Path(tmp) / "probe_s5e8855.nnc"
            out_ncp = Path(tmp) / "probe_s5e8855.ncp"
            res = emit_ncp_v26_nnc(out_nnc, model_name="probe_s5e8855", out_ncp_path=out_ncp)
            self.assertTrue(res["ok"])
            self.assertIs(res["isa_verified"], False)

            raw_nnc = out_nnc.read_bytes()
            raw_ncp = out_ncp.read_bytes()
            info = validate_and_inspect_model(raw_nnc)
            self.assertEqual(info["magic"], "ENNC")
            self.assertEqual(info["schema_version"], 211)
            self.assertEqual(info["subgraphs"][0]["operators"][0]["opcode"], "ENN_NPU")
            self.assertEqual(info["subgraphs"][0]["operators"][0]["target_hw"], 4)
            self.assertTrue(info["has_ncp_binary"])

            parsed = parse_nnc(out_nnc)
            self.assertEqual(parsed["schema_version"], 211)
            self.assertEqual(len(parsed["buffers"]), 2)
            self.assertEqual(parsed["buffers"][1]["size"], len(raw_ncp) + 1)
            self.assertEqual(parsed["buffers"][1]["offset"] % 4096, 0)
            self.assertEqual(len(parsed["ncp_sections"]), 1)

            sec = parsed["ncp_sections"][0]
            self.assertEqual(sec["tensor_name"], "NPU_BINARY")
            self.assertEqual(sec["file_offset"] % 4096, 0)
            self.assertEqual(sec["buffer_size"], len(raw_ncp) + 1)
            self.assertEqual(sec["hdr_size"], sec["body_offset"])
            self.assertEqual(sec["intrinsic_version"], "0x00000018")
            self.assertEqual(sec["abi_version"], "0x03010100")
            self.assertTrue(sec["magic2_valid"])
            self.assertEqual(parsed["compiler_metadata"]["SOC_TYPE"], "S5E8855")
            self.assertIs(parsed["compiler_metadata"]["ISA_VERIFIED"], False)
            self.assertEqual(parsed["compiler_metadata"]["ISA_STATUS"], ISA_STATUS)

            # Verify raw bytes at external Buffer[1] offset match raw_ncp byte-for-byte + trailing NUL
            off = sec["file_offset"]
            self.assertEqual(raw_nnc[off : off + len(raw_ncp)], raw_ncp)
            self.assertEqual(raw_nnc[off + len(raw_ncp)], 0)

    def test_wrap_rejects_short_payload(self) -> None:
        with self.assertRaises(ValueError):
            wrap_ncp_v26_in_ennc(b"short")
        ncp_bytes, _ = build_ncp_v26_binary()
        self.assertEqual(struct.unpack_from("<I", ncp_bytes, 0)[0], 0x0C0FFEE0)


if __name__ == "__main__":
    unittest.main()
