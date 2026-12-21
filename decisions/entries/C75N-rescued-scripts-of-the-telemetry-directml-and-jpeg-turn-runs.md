# C75N — Rescued scripts of the telemetry, DirectML and JPEG turn runs, and the lossless JPEG turn

**Status:** evidence, 2026-12-02 (scripts and result files of the runs of 2026-11-17 to 2026-11-21; PR: pending).

## Decision

[ADR-6TAA](6TAA-evidence-scripts-tracked-raw-output-not.md) keeps the script of a measurement in
`scripts/`. Some decided entries say that their scripts were scratch scripts that git does not have.
This entry keeps those scripts, with their private data removed. It also records the results of the
same runs that no entry records. It changes no decision and no decided entry.

1. **Telemetry probe.** [`c75n_telemetry_probe/`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/scripts/c75n_telemetry_probe) holds the scripts of
   [ADR-C9ME](C9ME-exit-hang-rate-with-the-telemetry-switch.md) and
   [ADR-J9KX](J9KX-exit-hang-of-the-full-run-with-the-telemetry-switch.md): `drive.py` (the watchdog,
   the hang rule and the rows), `child.py` with `mini_graphs.py` (the reproducer), `telemetry_probe.py`
   (the telemetry state and the library scan) and `night.sh` (the rounds). The full run uses `wrap.py`,
   `measure.py` and `native_stacks.py` of [`c6a5_exit_hang/`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/scripts/c6a5_exit_hang). The same
   scripts made the cells and the scan of
   [ADR-BZ7X](BZ7X-onnx-runtime-telemetry-switch-and-scan.md).
2. **DirectML trial.** [`c75n_directml/`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/scripts/c75n_directml) holds `trial/` (2026-11-18,
   sessions with `device_id`) and `branch/` (2026-11-19, the package sessions). Their numbers are in the
   Evidence of [ADR-W4NW](W4NW-gpu-preprocess-of-a-model-node-and-its-cpu-warning.md).
   [ADR-Z5X7](Z5X7-field-test-state-and-directml.md) uses the same DirectML work.
3. **JPEG turn study.** [`c75n_jpeg_rotation/`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/scripts/c75n_jpeg_rotation) holds the scripts of
   the turn cost and of the two Exif segments of skellyspecs
   [ADR-P245](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/tracker-pipelines/decisions/entries/P245-jpeg-frame-input.md), and
   of its rejected alternative "a lossless turn of the JPEG data".
4. **Lossless turn of JPEG data.** `tj3Transform` of libjpeg-turbo turns the coded blocks with no new
   encode. The probe turned 12 frames of four USB camera models (160x90 to 1920x1080, 4:2:2 and 4:2:0)
   by 90, 180 and 270 degrees: 36 turns.
   - 26 turns decode within 4 `uint8` steps of `cv2.rotate` of the decoded frame. A 4:2:2 frame turned
     by 90 or 270 degrees becomes 4:4:0. The output has no restart markers unless the caller sets them.
   - 10 turns put the partial edge blocks at the wrong side: up to 251 steps, and 70 % to 84 % of the
     values differ by more than 1. This occurs only for a frame with a side that is not a multiple of
     the MCU, for example 1920x1080 in 4:2:0. The option `PERFECT` refuses these 10 turns. The option
     `TRIM` drops the partial blocks and changes the size, for example to 1072x1920.
   - On the CPU, the transform alone takes 2.9 to 9.9 ms for one frame. The decode alone takes 2.8 to
     6.9 ms. A turn, then a decode, takes 1.40 to 2.27 times as long as a decode, then `cv2.rotate`.
   - On the GPU path, a turn on the CPU, then nvJPEG, takes 5.3 to 13.2 ms for one frame. nvJPEG, then a
     turn graph on `cuda`, takes 1.43 to 2.06 ms.
   - The files support the reason of P245: the lossless turn cannot turn each frame size exactly, and
     it is slower.

## Evidence

- JPEG turn: Windows 11, one RTX 3070, 28 logical CPUs, 2026-11-17. OpenCV 5.0.0, numpy 2.4.6,
  libjpeg-turbo 3.2.1 (a fixed string in `bench.py`), nvImageCodec 0.10.0, `cuda-cu13` 0.3.0. One run
  of `bench.py` for each part. Each cell: 20 warm-up calls, then 5 repeats of 200 calls, and the median
  of the 5 repeats. The CPU run passed the load gate of `run_gated.sh`. The GPU run did not pass it:
  other load was present. The pixel probe is deterministic and ran once.
- The numbers come from the result files of the local folder of the runs: `bench_cpu.log`,
  `bench_gpu.log`, `probe.log` and `probe_edges.log`, and for DirectML `results/*.json`. Git ignores
  that folder, and it is deleted after this entry.
  [`C75N-rescued-scripts-and-jpeg-turn.md`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/evidence/C75N-rescued-scripts-and-jpeg-turn.md) gives
  the tables with the file and line of each number, the other unrecorded results (three DirectML checks
  and the turn in a resize graph), and the list of the scripts that this entry does not keep, with the
  reason.
- Not confirmed by the files: the counts of C9ME and J9KX (the folder keeps 28 rows, with 11 runs of the
  C9ME series and its 1 hang); the 12 rounds of J9KX (`night.sh full` gives 6 rounds for each call);
  the Device item of Z5X7 (no kept script reads PDH counters); and the "no client" claim of BZ7X for
  the MIGraphX packs and the Windows ML TRT-RTX package (the kept scan has neither).
- No third-party code is copied. Each docstring gives the source of the code that a script needs: the
  libjpeg-turbo DLL, and the graph helper at commit 2635a03e of this repository.
- The cleanup changed only local paths: they are now arguments or paths relative to the script. An AST
  compare with the original scripts shows no other change. No test runs these scripts.
