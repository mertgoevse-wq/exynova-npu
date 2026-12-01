"""Round-trip tests for the standalone ENNC/NCP tooling."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ennc_inspect import NCP_MAGIC1, NCP_MAGIC2, parse_ncp_header, parse_nnc  # noqa: E402
from model_to_nnc import (  # noqa: E402
    build_minimal_add_flatbuffer,
    build_mlp_ennc_flatbuffer,
    convert_tflite_to_nnc,
    validate_and_inspect_model,
)


class EnncTests(unittest.TestCase):
    def test_synthetic_add_container_parses(self):
        raw = build_minimal_add_flatbuffer(b"ENNC", schema_version=211, target_hw=2)
        info = validate_and_inspect_model(raw)
        self.assertEqual(info["magic"], "ENNC")
        self.assertEqual(info["schema_version"], 211)
        self.assertEqual(len(info["subgraphs"]), 1)
        self.assertEqual(info["subgraphs"][0]["operators"][0]["opcode"], "ADD")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "add.nnc"
            path.write_bytes(raw)
            parsed = parse_nnc(path)
        self.assertEqual(parsed["magic"], "ENNC")
        self.assertEqual(parsed["schema_version"], 211)
        self.assertEqual(parsed["ncp_sections"], [])
        self.assertEqual(len(parsed["subgraphs"]), 1)

    def test_synthetic_mlp_container_parses(self):
        raw = build_mlp_ennc_flatbuffer(dim=8, target_hw=2, schema_version=211)
        info = validate_and_inspect_model(raw)
        self.assertEqual(len(info["subgraphs"][0]["operators"]), 3)
        self.assertFalse(info["has_ncp_binary"])

    def test_tflite_identifier_is_rewritten_only_after_validation(self):
        tfl = build_minimal_add_flatbuffer(b"TFL3", schema_version=3, target_hw=None)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "add.tflite"
            dst = Path(tmp) / "add.nnc"
            src.write_bytes(tfl)
            convert_tflite_to_nnc(src, dst, quiet=True)
            raw = dst.read_bytes()
        self.assertEqual(raw[4:8], b"ENNC")
        self.assertEqual(raw[0:4], tfl[0:4])

    def test_ncp_v26_header_is_parsed(self):
        block = bytearray(0xC8)
        struct.pack_into("<I", block, 0, NCP_MAGIC1)
        struct.pack_into("<IIII", block, 4, 26, 0xC8, 0x12345678, 0xABC)
        block[20:28] = b"add_test"
        struct.pack_into("<I", block, 0xC4, NCP_MAGIC2)
        info = parse_ncp_header(bytes(block), 0, len(block))
        self.assertIsNotNone(info)
        assert info is not None
        self.assertTrue(info["magic2_valid"])
        self.assertEqual(info["hdr_version"], 26)
        self.assertEqual(info["model_name"], "add_test")

    def test_invalid_magic_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.nnc"
            path.write_bytes(b"\x00" * 64)
            with self.assertRaises(ValueError):
                parse_nnc(path)


if __name__ == "__main__":
    unittest.main()
