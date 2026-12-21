# W4NW — GPU preprocess of a model node and its CPU warning

**Status:** absorbed into [Running: Fields](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/tracker-pipelines/running.md#fields), [Running: Behaviour](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/tracker-pipelines/running.md#behaviour), [Running: Implementer guidance](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/tracker-pipelines/running.md#implementer-guidance), [Timing: Fields](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/tracker-pipelines/timing.md#fields), [Timing: Implementer guidance](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/tracker-pipelines/timing.md#implementer-guidance), [ONNX model node: Implementer guidance](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/tracker-pipelines/nodes/onnx_model.md#implementer-guidance), 2026-11-18 (user; PR: pending).

## Decision

1. On the EPs `cuda` and `trt-rtx`, an `onnx_model` node runs its preprocess as a graph of ONNX
   nodes in its own session. The run binds the output of the graph to the input of the model session
   in GPU memory. On each other EP, the node uses the CPU preprocess. This is the value `auto` of
   item 6. Item 6 gives the other values.
   - The EPs `cuda`, `trt-rtx` and `directml` have the wiring for the graph (`GRAPH_EPS`). `auto`
     uses it only on `cuda` and `trt-rtx` (`GRAPH_DEFAULT_EPS`).
   - On `directml`, the run decodes each JPEG buffer on the CPU, with no warning. The graph takes
     each frame in CPU memory and copies it to GPU memory in its own run. The bound DML memory has
     the device id 0 on each GPU, because the session selects the GPU.
2. A node that runs the graph uses the CPU preprocess when the graph refuses the combination of
   the sidecar, when a graph session does not build, or when the node has graph sessions for 4 sets
   of frame sizes on the device.
3. In each case of item 2, the run gives the warning `preprocessed_on_cpu`, one time for each node
   and reason. With `auto`, a node on an other EP gives no such warning. With `cpu`, the run gives
   no such warning. With `gpu`, a node on an EP with no wiring for the graph gives the warning with
   the reason `ep_not_wired`, one time for each node, at the start of the run.
4. The node builds a graph session at the first call with a set of frame sizes. The run has no
   parameter for the frame sizes.
5. The timing header shows the preprocess provider at the start of the run. A later change to the
   CPU preprocess gives the warning and does not change the header. In a run with the value `cpu`
   of item 6, the header shows the CPU preprocess (null) from the start of the run.
6. The run has one parameter for the place of the preprocess: `auto`, `cpu` or `gpu`. Its default
   is `auto`. Another value fails at the start of the run.
   - `auto` uses the graph on the EPs that a certification report confirms, `cuda` and `trt-rtx`.
     It uses the CPU preprocess on each other EP, with no warning. `directml` has the wiring, but
     `auto` does not use it until a reviewed certification report from AMD hardware confirms it.
   - `cpu` uses the CPU preprocess on each EP. It also forces the JPEG decode to the CPU: no GPU
     JPEG decoder opens, and no frame uploads. Only the model runs on the EP. The run gives no
     warning `preprocessed_on_cpu` and no warning `jpeg_decoded_on_cpu`. `cpu` is for a benchmark
     of the CPU path against the GPU path.
   - `gpu` uses the graph on each EP that has the wiring for it, also on an EP that no
     certification report confirms yet. In this version, `cuda`, `trt-rtx` and `directml` have the
     wiring.
     On an EP with no wiring, the node uses the CPU preprocess. `gpu` is for a certification run on
     an EP that is not confirmed yet.
   - The CLI flag is `--preprocess`, with the value `auto`, `cpu` or `gpu`. Its default is `auto`.

## Reason

- The CPU preprocess of the detector is the largest host cost of a call. With the graph, the span
  `person.preprocess` of 3 frames of 1280x720 went from 12.71 to 1.60 ms on `cuda` and from 12.64
  to 0.50 ms on `trt-rtx`, on one RTX 3070
  ([ADR-1SZ9](1SZ9-gpu-preprocess-and-gpu-jpeg-decode-in-the-pipeline-run.md)).
- A warning must show a lost gain. A run on the EP `cpu` loses none, so it gets no warning.
- The run cannot know the frame size before the first frame.
- A set of frame sizes needs its own session, because the graph has one input for each frame. In a
  run whose image size changes at each call, a session for each size costs build time and GPU
  memory. The cap of 4 limits that cost.
- An accuracy run uses the EP `cpu`, so it has the CPU preprocess with the default `auto`.
- A benchmark of the CPU path against the GPU path must run both paths on the same EP. With `cpu`,
  the caller asks for the CPU path, so no gain is lost without notice, and the run gives no warning.
- A certification run must test the graph on an EP before a reviewed report confirms that EP.
  With `gpu`, the caller asks for the graph. An EP with no wiring cannot give it, so the run gives
  the warning.
- DirectML is for AMD GPUs on Windows
  ([ADR-Z5X7](Z5X7-field-test-state-and-directml.md)). No AMD GPU ran the graph yet, so `auto`
  does not use it on `directml`.
- A DML frame that the caller uploads before the run is not reliable (Evidence). A frame in CPU
  memory costs one copy for each node, not one for each camera.

## Consequences

- The graph and the CPU preprocess agree within the resize limit of `pre.resize.interpolation`
  ([ADR-J1HK](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/model-sidecars/decisions/entries/J1HK-resize-pixel-tolerance.md)), not
  bit for bit.
- The first call with a new set of frame sizes is slower by the build time of the session.

## Evidence

One RTX 3070, Windows 11, `onnxruntime-windowsml` 1.30.0, DirectML.dll 1.15.4, no AMD GPU.

- Trial, 2026-11-18, scratch scripts (not in git), sessions with the option `device_id`: each graph node of both shipped
  sidecars runs on DML; a cubic letterbox `Resize` goes to the CPU EP (`session_not_built`); the
  model output after the bound graph equals the host route, 0 of 1000 runs unequal.
- 2026-11-19, the package sessions (`build_session`, EP device): `run_jpeg_certification("directml")`
  gives no `fail`. The graph is within the resize limit, also for ROIs at the far corner of a
  3840x2160 frame. The DML hand-over is bitwise equal in 300 of 300 repeats. A frame from
  `OrtValue.ortvalue_from_numpy(..., "dml")` gives a wrong graph output in 25 of 50 repeats
  (`frame_upload`). The pipeline outputs of `gpu` and `cpu` are equal on 8 frames. On the UHD 770
  (DXGI adapter 1), the binding of the device ids 1 and 2 is not recorded; measure it again.
