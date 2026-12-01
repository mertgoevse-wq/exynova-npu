# Samsung NPU notes (Exynos 1580 / Galaxy A56)

## What runs today

* ENN Framework **2.3.30** is present on Android 17.
* In a normal Android APK (`untrusted_app`) `EnnInitialize()` succeeds. The
  ExyNova Hardware Lab attaches
  `SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc` and reports
  **NPU 12.2 ms (0.8× vs CPU)** for the image path. This is a real ENN execution,
  verified from the app UI and ENN framework logs.
* Precompiled sister-model NCP v26 containers (Exynos 8845 / Rose / Santa) are
  accepted by the driver. The NCP header carries
  `magic1=0x0C0FFEE0`, `magic2=0xC0DEC0DE`, `hdr_version=26` and a body of
  command-queue/DMA/LLC records.
* In `adb shell` (`u:r:shell:s0`) ENN initialization fails with
  `ENN_RET_FAILED(1)` because `/dev/vertex10` is `rw=NO` and Binder is blocked.
  A shell-only failure must not be reported as "the device has no NPU".

## What does not run

An arbitrary LLM graph cannot be lowered to this NPU with public tools:

1. The NPU executes a vendor **NCP v26** program inside an `ENN_NPU` op. There is
   no open assembler/compiler for its `cmdq isa`, DMA and LLC tables.
2. Samsung's public **Exynos AI LiteCore 1.2** SDK documents compilation targets
   **E9955 (Exynos 2500)** and **E9965 (Exynos 2600)** only. S5E8855 (Exynos 1580)
   is not a supported target. Its host compiler is x86_64 Linux and its runtime
   is arm64 Android; it is not an NCP v26 generator for this SoC.
3. NNAPI on this Android build exposes only `nnapi-reference` (0 accelerators).
4. Transformer inference has dynamic sequence lengths and a KV cache; even a
   vendor NPU compiler would partition those parts to CPU/GPU.

Therefore the ExyNova compiler packages vendor-compiled `.nnc` payloads as
`NPU*` sections and records `plan.npu.status=packaged`, but keeps
`plan.npu.status=blocked` when no payload exists. It never labels a GPU/CPU
kernel as NPU work.

## What this repository provides

* `ennc_inspect.py` reads the ENNC FlatBuffer, its tensors, operators,
  `ENN_NPUOptions` FlexBuffer metadata, and every embedded NCP header.
* `model_to_nnc.py` builds valid synthetic ENNC v211 test containers and can
  rewrite a validated TFLite `TFL3` identifier to `ENNC`.
* `examples/add_hw2.nnc` is a synthetic test container, not a vendor model.

The missing piece is the proprietary NCP code generator, not the container
parser. Anyone with a licensed `nncontainer-gen`/NPUC binary can feed its output
through this inspector and then package the resulting `.nnc` with ExyNova.
