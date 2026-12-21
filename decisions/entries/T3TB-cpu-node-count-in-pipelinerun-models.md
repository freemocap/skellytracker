# T3TB — `PipelineRun.models` gives the CPU node count and the CPU op types of each model session

**Status:** absorbed into [`run.py`](../../skellytracker/core/pipelines/run.py), [`skellytracker/AGENTS.md#layout`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/AGENTS.md#layout), 2026-11-23 (absorb at landing; PR: pending). It was `accepted` on 2026-11-23 (user).

## Decision

1. Each item of `PipelineRun.models` for an `onnx_model` node has two more keys: `cpu_nodes`, an
   `int`, and `cpu_op_types`, a `tuple` of `str`. They come from `SessionReport.cpu_nodes` and
   `SessionReport.cpu_op_types` of the model session of the node.
2. For a node with a session on each of two or more GPUs, the values are those of the session of
   the first GPU, as `cpu_threads` and the timing header give them.
3. A node that does not run, because a `replay` tap gives its ports, has `None` in both keys, as in
   `execution_provider`, `device` and `cpu_threads`.
4. The item stays a `dict`. The other execution facts of the timing header (`artifact_sha256`,
   `ep_options`, `gpu_uuid`, `requested_ep`) are not in the item yet.

## Reason

- The user ruled the order of work: "the CPU node count in `PipelineRun.models` for the freemocap
  panel". The realtime metrics panel of freemocap shows how many nodes of each model fall back to
  the CPU.
- Before this entry, the count was only in the timing header and in the warning
  `ep_partial_placement`. An application must not read the timing file for a live value. A fact that
  an application needs gets a field of `PipelineRun.models` (`skellytracker/AGENTS.md`, the row
  `core/eps/`).
- The pipeline spec does not name `PipelineRun.models` and has no field list of it. The sidecar
  spec asks only for three values of the run metadata (`specs/model-sidecar/common/identity.md`).
  Thus two more keys are no spec change.

## Evidence

- Code facts: `PipelineRun.models` of `skellytracker/core/pipelines/run.py`;
  `Executor._node_items` of `skellytracker/core/pipelines/_runtime/executor.py` writes the same
  values in `execution` of the timing header; `RunSessions.partial_placement` of
  `skellytracker/core/pipelines/_runtime/sessions.py` gives the warning.

## Alternatives rejected

- A frozen dataclass for the item. The item is a `dict` today, and an application reads it by key.
  A new type changes each caller, and the panel needs only two values.
- The sum of the counts of all GPU sessions of a node. The timing header gives the first GPU, and
  the sessions of one node have the same model and the same EP.

## Open work

[open-work.md](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/open-work.md)
