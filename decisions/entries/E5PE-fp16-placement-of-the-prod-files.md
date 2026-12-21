# E5PE — fp16 placement of the model files of `prod` on `cuda` and `trt-rtx`

**Status:** evidence, 2026-12-09 (measurement of stage 1.3 of the implementation plan; PR: pending).

## Decision

[ADR-73Q4](73Q4-local-gpu-gate-of-the-ep-api.md) item 5 found 3 `Clip` nodes on the CPU EP in 5
opset 11 files of the first export of `rtmw-wholebody133`, with `cuda`. This run does the same
check on the model files that the package sidecars name.

1. **What ran.** `uv run pytest -m "gpu and not pyinstaller" skellytracker/tests/test_eps_gpu_gate.py -k fp16`,
   with `SKELLYTRACKER_GPU_GATE_MODELS` set to `skellytracker/core/model_zoo`. The test builds a
   session with `eps.build_session()` and the default options of the EP for fp16, and it reads
   `SessionReport.cpu_nodes`.
2. **The files.** The 4 fp16 files of the package sidecars: `yolox-person-m_b3_fp16.onnx`,
   `rtmw-wholebody133-m_b3_fp16.onnx`, `rtmw-wholebody133-l-256_b3_fp16.onnx` and
   `rtmw-wholebody133-l-384_b3_fp16.onnx`. The SHA-256 of each local file is equal to the `sha256`
   of its artifact in the sidecar. Thus each file is the file of the model repository `prod`.
3. **Result.** Each of the 4 files has 0 nodes on the CPU EP, with `cuda` and with `trt-rtx`. The
   defect of ADR-73Q4 item 5 is not in these files.

## Reason

- The gate of stage 1.3 needs `cpu_nodes` 0 for each fp16 artifact of `yolox-person` and
  `rtmw-wholebody133`. ADR-73Q4 left one exception, on files that the re-export replaced.

## Evidence

- Host: NVIDIA RTX 3070 (CC 8.6, 8 GB), driver 610.88, Windows 11 build 26300, CPython 3.13.18,
  `onnxruntime` 1.30.0, the packs `cuda-cu13` 0.2.0 and `trt-rtx-cu13` 0.5.0.
- Test: [`test_eps_gpu_gate.py`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/tests/test_eps_gpu_gate.py). Result: 2 passed
  (one test for each EP), 1 run.
- Not measured: a file of the channel `experimental`, a GPU with CC 7.5, Linux and macOS.

## Open work

See [open-work.md](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/open-work.md).
