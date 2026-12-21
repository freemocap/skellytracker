# MTC2 — The first call of a pipeline run costs 0.1 to 0.26 s on JPEG frames; the start costs 1.7 to 2.9 s

**Status:** evidence, 2026-12-02 (measured by this session).

## Evidence

[`mtc2_first_call_cost.py`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/scripts/mtc2_first_call_cost.py) starts the built-in pipeline
`yolox-rtmw-wholebody@skellytracker` in the running mode `live` on 3 cameras. It sends 6 calls with
a grey frame, so the person detector finds nobody and the keypoint node does not run. Then it sends
8 calls with the test frames of the package, which show one person. It times the start and each
call.

Run: Windows 11, one RTX 3070, Python 3.13.18, skellytracker at `899b52f3`, the EP packs of the EP
store. One run for each row, except the two rows of `trt-rtx` at 1920x1080, which are two runs in a
row. The spread is not measured.

| EP | Frames | Start, s | First call, ms | Next calls, ms | First call with a person, ms | Next calls, ms |
|---|---|---|---|---|---|---|
| `trt-rtx` | JPEG 1920x1080, first run | 2.62 | 259 | 15 | 195 | 9 |
| `trt-rtx` | JPEG 1920x1080, second run | 2.64 | 175 | 16 | 130 | 10 |
| `trt-rtx` | JPEG 720x1280 | 2.93 | 181 | 14 to 17 | 131 | 6 to 10 |
| `cuda` | JPEG 1920x1080 | 1.74 | 104 | 28 | 83 | 16 |
| `trt-rtx` | array 1920x1080 | 2.71 | 20 | 13 | 42 | 26 |

A fresh Python process on `trt-rtx`, one run: `import skellytracker.core.pipelines` takes 1.30 s,
and `load_pipeline` with `start_pipeline` takes 3.13 s. Thus 4.44 s pass before the first call.

[`mtc2_gil_hold_at_start.py`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/scripts/mtc2_gil_hold_at_start.py) does the steps of a start in a
worker thread. The main thread runs a loop that sleeps 1 ms, and a pass of 50 ms or more is a gap:
the main thread did not get the interpreter lock (the GIL). 3 runs, `trt-rtx` from
`eps.recommend("performance")`, 3 cameras:

| Step in the worker thread | Time, ms | Main thread stopped, ms | Longest gaps, ms |
|---|---|---|---|
| The import of the package | 1282 to 1668 | 0 | none |
| `eps.recommend("performance")` | 104 to 116 | 0 | none |
| `load_pipeline` | 373 to 398 | 0 | none |
| `start_pipeline` | 2593 to 3001 | 2246 to 2629 | 1027 to 1319, 1005 to 1105, 205 to 226 |
| The first `process_batch`, JPEG frames | 259 to 319 | 187 to 230 | 95 to 123, 92 to 107 |
| Each later `process_batch` | 10 to 13 | 0 | none |
| `close` | 68 to 108 | 53 to 88 | 53 to 88 |

## What the numbers show, and their limits

- The model sessions are warm when `start_pipeline` returns: `eps.build_session` does one run on
  zero inputs for each session.
- On JPEG frames, the first call that uses an `onnx_model` node builds the preprocess session of
  that node for the frame sizes of the call. This is the cost of the first call, and of the first
  call with a person for the keypoint node. On array frames with `preprocess="auto"` the node uses
  the CPU preprocess, and the first call has no such cost.
- An application that starts its inference worker as a new process waits for the import and the
  start, about 4.4 s here, not for the first call. The freemocap session saw a stall of about 5 s at
  each realtime start on 2026-12-02. These numbers agree with that cause. No run of freemocap
  measured it.
- The 3.13 s of the start is not split into the session builds, the engine load and the checks.
- `start_pipeline` keeps the GIL for about 85 % of its time, in three gaps. A thread of the same
  process cannot run Python code in a gap. The script does not show which call makes each gap. The
  two long gaps and the two model sessions of the pipeline have the same count, so the build of an
  ONNX Runtime session is the probable cause. This is inferred, not measured.
- A caller that must stay live during a start must do the start in an other process, or before
  it needs its own threads.
- The frame size 1920x1080 was new to the engine cache at the first run. The script did not empty
  the cache. A start after a new EP pack or a new model file is not measured here.
