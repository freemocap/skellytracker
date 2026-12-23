# P3Y5 — The first upstream release of the pipelines: beside the old tracker, with no JPEG and no certify

**Status:** accepted, 2026-12-21 (user).

## Decision

This branch adds the pipelines, the sidecars and the EP packs to the `development` branch of `freemocap/skellytracker`. The
other entries of this log come from the working branch
[`dom/sidecars-pipelines-jpegs`](https://github.com/domisjustanumber/skellytracker/tree/dom/sidecars-pipelines-jpegs).
Where they differ from this entry, this entry applies here.

1. **Beside the old tracker.** The code of `Tracker` and its tests stay. This replaces the merge with `ours` of
   [6Z51](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/entries/6Z51-working-branch-upstream-merge-and-old-tracker.md).
2. **`cuda` of the old tracker.** `OnnxSession` with `cuda` runs on the EP pack `cuda` when ONNX Runtime has no built-in
   CUDA EP. It takes no `device_id`: a request for one raises an error. The classic `trt` EP is not available, because
   its last ONNX Runtime release needs CUDA 12.
3. **Decoded frames only.** `Frame.image` is a BGR array, and each preprocess runs on the CPU. There is no JPEG decode,
   no GPU preprocess, no parameter `preprocess` and no pack `gpu-jpeg-cu13`. The entries for them do not apply:
   [W4NW](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/entries/W4NW-gpu-preprocess-of-a-model-node-and-its-cpu-warning.md), [88ZB](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/entries/88ZB-gpu-jpeg-decoder-component-of-the-ep-catalog.md) and
   the later entries that change them.
4. **No certify.** `skellytracker.certify()` and its suite are not in this branch.
5. **The check rule is off by default.** An EP runs on each GPU that the EP catalog permits, with no reviewed row
   and no quick check. `set_check_rule(True)` switches the rule of [21BK](21BK-quick-check-local-pass-and-hand-in.md) on.
   An EP that failed on this PC stays blocked. `skellytracker-eps retry KEY` removes that block.

## Reason

- Item 1: the team uses the old tracker. FreeMoCap must be able to run each of the two until the pipelines replace it.
- Items 3 and 4: FreeMoCap `development` gives decoded frames, and the certify work has its own schedule. A smaller
  change is easier to review.
- Item 5: with no certify there are no reviewed rows, so the rule would stop each GPU.

## Consequences

- An EP can run on a GPU model that no person checked. A crash can occur one or two times before the EP is blocked.
- `skellytracker.timing/1` files keep the header field `jpeg_decode`, with the value `cpu`: the format does not change.

## Alternatives rejected

- A PR of the working branch as it is: its merge with `ours` deletes upstream code.
- ONNX Runtime 1.26 with CUDA 12 for the old tracker beside 1.30: one environment holds only one ONNX Runtime.
