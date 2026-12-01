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
| Rewrite a validated TFLite FlatBuffer identifier to ENNC | **working** | `model_to_nnc.py tflite2nnc` |
| Execute vendor-compiled `.nnc` on a real NPU | **working in an Android app context** | ENN 2.3.30, `/dev/vertex10`; shell is SELinux-blocked |
| Compile an arbitrary LLM graph into NCP v26 | **blocked** | Samsung does not publish the offline `nncontainer-gen` / NPUC compiler for Exynos 1580 |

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
```

## Using it from another agent

The two entry points are plain stdin/stdout-free CLIs and can be imported:

```python
from ennc_inspect import parse_nnc
from model_to_nnc import build_mlp_ennc_flatbuffer, validate_and_inspect_model

info = parse_nnc(Path("model.nnc"))
print(info["compiler_metadata"]["NCP_VERSION"], info["ncp_sections"])
```

Use `parse_nnc()` before packaging a `.nnc` into an `.exyllm v4` NPU segment:
the ExyNova compiler accepts vendor-compiled NCP payloads through
`--npu-segments`, records their SHA-256, and reports `plan.npu.status=packaged`.
It never retargets a CPU/GPU graph to the NPU without that payload.

## Verified environment (2026-12-01)

* Samsung Galaxy A56 5G, Exynos 1580 (`S5E8855`), Android 17, ENN Framework 2.3.30.
* In a normal APK (`untrusted_app`), `EnnInitialize()` succeeds and the bundled
  `SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc` runs; the app UI reports
  `NPU 12.2 ms (0.8x vs CPU)`.
* In `adb shell` (`u:r:shell:s0`), ENN initialization is blocked by
  SELinux/Binder (`ENN_RET_FAILED(1)`), so shell-only probes are not evidence
  that the NPU is unavailable.
* Samsung Exynos AI LiteCore 1.2 (public SDK) supports compilation targets
  **E9955 (Exynos 2500)** and **E9965 (Exynos 2600)**, not S5E8855. Its package
  contains x86_64 Linux host libraries and an on-device arm64 runtime; it is not
  a source of NCP v26 code for Exynos 1580.

See [`docs/NPU_NOTES.md`](docs/NPU_NOTES.md) for the detailed evidence and the
remaining compiler blocker.

## Tests

```bash
python -m unittest discover -s tests -v
```

## License

Apache-2.0. No Samsung proprietary binaries, model weights or NCP payloads are
redistributed.
