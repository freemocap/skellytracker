# BSP7 — Certify with the RTMW size `l-256`, and a download of the model files from `prod`

**Status:** evidence, 2026-12-08 (record of the measurements of the session of 2026-12-08; the user
asked for the record).

## Decision

This entry records measurements. It changes no rule and no value.

The built-in pipeline `yolox-rtmw-wholebody` uses the RTMW size `l-256` from 2026-12-08, and the
checks of `certify()` run that pipeline. The values of the `certification` block of
`skellytracker/core/eps/ep_catalog.yaml` were measured with the size `m`
([ADR-ZGF5](ZGF5-certify-measurements-of-2026-11-18.md)).

All runs are from one Windows 11 host with one NVIDIA RTX 3070 (`10de:2484`, driver 610.88) and one
Intel UHD 770 (`8086:a780`), at the skellytracker commit `f2e942ff`. The models are
`yolox-person@openmmlab-exporter` 1.0.0, size `m`, and `rtmw-wholebody133@openmmlab-exporter` 1.1.0,
size `l-256`. Each certify run had a new, empty EP store and a new, empty EP cache, so each
`trt-rtx` session built its engine.

1. **Level `full` on `trt-rtx` and `cuda`, 3 runs.** Each run: 88 checks `pass`, 18 `record-only`,
   none failed. The length of a run was 156.7 s to 177.7 s.

   | Check | Value | `trt-rtx` | `cuda` | Catalog |
   |---|---|---|---|---|
   | `video` | seconds | 10.1 to 11.0 | 4.4 to 4.6 | `seconds`: 15 and 8 |
   | `video` | `box_iou_min` | 0.985 | 0.985 | `box_iou_min`: 0.9 |
   | `video` | `keypoint_box_fraction_max` | 0.005775 | 0.00741 | `keypoint_box_fraction_max`: 0.01 |
   | `video` | `keypoint_px_max` | 6.28 | 8.057 | none |
   | `probe` | seconds | 1.4 to 1.6 | 1.4 | none |
   | `live` | seconds | 5.1 to 5.2 | 4.3 to 4.4 | none |

   A value with one number was the same in each run. The check `cpu:video` took 6.8 s to 8.0 s.
2. **The values of the catalog do not change.** Each time is below its estimate, and each compared
   value is inside its limit. With the size `m`, ADR-ZGF5 gave a box IoU of 0.9985 to 0.9990 for
   `trt-rtx` and 0.9890 for `cuda`, and a largest keypoint box fraction of 0.0041 to 0.0047 and
   0.0056. With the size `l-256`, the largest keypoint box fraction of `cuda` uses 74% of the limit.
3. **Level `quick`, default selection, 3 runs.** Each run: 11 checks `pass`. The length of a run was
   29.9 s to 30.7 s, against the limit of 65 s. The pairs of `trt-rtx` and `cuda` on the RTX 3070
   were `skipped` as `reviewed`. The runs checked `directml` on the two GPUs (`video`: 3.5 s to
   3.6 s, and 4.9 s to 5.0 s) and `mediapipe:smoke` (3.3 s to 3.4 s).
4. **Download from `prod`, 1 run.** The package ran from a new clone with no ONNX file, with a new,
   empty model cache. For each of the two built-in ONNX pipelines, `plan_pipeline_download` gave a
   plan with no file without an address, `download_models` downloaded it from `huggingface.co`, each
   file had the size and the SHA-256 of its plan item, the pipeline was then `available` with an
   empty plan, and one test frame of `certify()` ran on the CPU EP with one present person.
   - `yolox-rtmw-wholebody`: 4 files (`yolox-person` `m` and `rtmw-wholebody133` `l-256`, fp32 and
     fp16), 495,511,222 bytes, 5.4 s.
   - `yolox-rtmw-wholebody-high-res`: 2 files (`rtmw-wholebody133` `l-384`, fp32 and fp16),
     344,185,764 bytes, 3.9 s. The plan did not list the two `yolox-person` files again.

   The times are from one network connection. They are not a benchmark.

## Reason

The change of the default pipeline to the size `l-256` changed the model of each certify check. The
download API had run only on fake responses. The user asked for a record of the two results.

## Evidence

- Tool: `skellytracker.certify()` and the download API of `skellytracker.core.detectors` and
  `skellytracker.core.pipelines`, at the commit `f2e942ff`, with ONNX Runtime 1.30.0,
  `onnxruntime-ep-cuda13` 0.2.0 and `onnxruntime-ep-nv-tensorrt-rtx-cu13` 0.5.0.
- Scripts: [`certify_run.py`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/scripts/bsp7_l256_measurements/certify_run.py) and
  [`download_run.py`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/scripts/bsp7_l256_measurements/download_run.py). Their docstrings give the
  commands. The certify commands were `certify_run.py OUT full 3 trt-rtx cuda` and
  `certify_run.py OUT quick 3`.
- The certify runs wrote nothing to the EP store of the user: the installed packs were the
  read-only bundled folder of each run. The download run wrote nothing to the download folder of
  the user.
- The report files and the downloaded files are raw output. They are not in git.
- Not measured: an other system, an other GPU, the level `full` with the default selection, and
  the pipeline `yolox-rtmw-wholebody-high-res` in `certify()`.
