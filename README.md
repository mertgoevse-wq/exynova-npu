# ExyNova NPU Tools

**ENNC / NCP v26 container inspector and TFLite→ENNC translator for Samsung Exynos NPUs.**

This repository is the standalone, Apache-2.0 toolchain extracted from the
ExyNova project. It is intentionally explicit about what is and is not possible
on a Galaxy A56 (Exynos 1580 / S5E8855):

| Capability | Status | Evidence |
|---|---|---|
| Parse `.nnc` (ENNC FlatBuffer), tensors, operators, ENN_NPUOptions | **working** | `ennc_inspect.py` |
| Parse embedded NCP v26 header (`0x0C0FFEE0` / `0xC0DEC0DE`) | **working** | `ennc_inspect.py` |
| Build synthetic ENNC v211 ADD/MLP/FC containers | **working** | `model_to_nnc.py` |
| Emit clean-room S5E8855 NCP v26 + external 4096-aligned ENNC v211 (`TargetHw=4`, `NPU_BINARY`) | **working (structural only)** | `ncp_v26_emitter.py` |
| Rewrite a validated TFLite FlatBuffer identifier to ENNC | **working** | `model_to_nnc.py tflite2nnc` |
| Execute vendor-compiled `.nnc` on a real NPU | **working in an Android app context** | ENN 2.3.30, `/dev/vertex10`; shell is SELinux-blocked |
| Compile an arbitrary LLM graph into NCP v26 | **blocked (`BLK-05`)** | Clean-room `TargetHw=4` reaches `VS4L S_GRAPH` on `/dev/vertex10` and fails with `RequestUniqueId v5 Failed, errno(14)` without proprietary `cmdq isa` |

Rewriting `TFL3` to `ENNC` is a **container translation**, not NPU code
generation. The NPU executes the precompiled NCP bytecode inside a vendor
`.nnc`; a container without an `ENN_NPU` op and NCP payload will only use the
ENN Unified CPU/GPU paths. We do not fabricate that bytecode.

## Install

Python 3.10+ and no third-party dependencies:

```bash
python ennc_inspect.py path/to/model.nnc
python ennc_inspect.py path/to/model.nnc --json
python model_to_nnc.py build-add-nnc examples/add_hw2.nnc --target-hw 2
python model_to_nnc.py build-mlp-nnc examples/mlp_hw2.nnc --dim 16 --target-hw 2
python model_to_nnc.py tflite2nnc model.tflite model.nnc
python ncp_v26_emitter.py out_s5e8855.nnc --name demo --json
```

## Using it from another agent

The entry points are plain stdin/stdout-free CLIs and can be imported:

```python
from ennc_inspect import parse_nnc
from model_to_nnc import build_mlp_ennc_flatbuffer, validate_and_inspect_model
from ncp_v26_emitter import build_ncp_v26_binary, emit_ncp_v26_nnc, wrap_ncp_v26_in_ennc

info = parse_nnc(Path("model.nnc"))
print(info["compiler_metadata"]["NCP_VERSION"], info["ncp_sections"])
```

Use `parse_nnc()` before packaging a `.nnc` into an `.exyllm v4` NPU segment:
the ExyNova compiler accepts vendor-compiled NCP payloads through
`--npu-segments`, records their SHA-256, and reports `plan.npu.status=packaged`.
It never retargets a CPU/GPU graph to the NPU without that payload.

## Verified environment & S5E8855 ABI measurements (2026-12-02)

* Samsung Galaxy A56 5G, Exynos 1580 (`S5E8855`), Android 17, ENN Framework 2.3.30.
* In a normal APK (`untrusted_app`), `EnnInitialize()` succeeds and the bundled
  `SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc` runs (`NPU 12.2 ms`,
  `NpuUserDriver::CommitSubGraph()` -> `/dev/vertex10`).
* In `adb shell` (`u:r:shell:s0`), ENN initialization is blocked by
  SELinux/Binder (`ENN_RET_FAILED(1)`), so shell-only probes are not evidence
  that the NPU is unavailable.
* Samsung Exynos AI LiteCore 1.2 (public SDK) supports compilation targets
  **E9955 (Exynos 2500)** and **E9965 (Exynos 2600)**, not S5E8855. Its package
  contains x86_64 Linux host libraries and an on-device arm64 runtime; it is not
  a source of NCP v26 code for Exynos 1580.
* Verified A56 `SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc` binary ABI:
  * **ENNC v211 container:** `schema_version = 211`, external page-aligned
    `Buffer[1]` (`Buffer.offset` slot `1` UINT64, `Buffer.size` slot `2` UINT64,
    `Buffer.data` slot `0` omitted), NCP v26 payload placed at `(len(fb) + 4095) & ~4095`,
    payload tensor `"NPU_BINARY"`, operator `ENN_NPU (1013)` with `target_hw = 4` (slot `9`).
  * **NCP v26 header & vector strides:** `hdr_size == body_offset`,
    `intrinsic_version = 0x00000018`, `abi_version = 0x03010100`, `body_ver = 0`,
    `unique_id = 0`, `rq_vec_sz = 0`, `addr_vec` at `0xC8` (`16 B`),
    `mem_vec` (`36 B` / 9×u32), `grp_vec` (`68 B` / 17×u32), `thr_vec` (`28 B` / 7×u32),
    `llc_vec` (`16 B` + 4B align to `body_offset`).
  * Clean-room structural containers reach `VS4L S_GRAPH` inside `npu.ko` and fail
    with `RequestUniqueId v5 Failed, errno(14)` (`ISA_VERIFIED = False`,
    `ISA_STATUS = "structural_only_blk05_closed_microcode"`).

See [`docs/NPU_NOTES.md`](docs/NPU_NOTES.md) for the detailed evidence and the
remaining compiler blocker.

## Tests

```bash
python -m unittest discover -s tests -v
```

## License

Apache-2.0. No Samsung proprietary binaries, model weights or NCP payloads are
redistributed.
