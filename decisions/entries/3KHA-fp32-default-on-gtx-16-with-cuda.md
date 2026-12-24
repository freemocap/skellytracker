# 3KHA — fp32 is the default precision on a GTX 16 GPU with the EP cuda

**Status:** accepted, 2026-12-16 (user; request of the freemocap session).

## Decision

This entry replaces item 12 of [ADR-P1F3](P1F3-hardware-probe-devices-and-multi-gpu.md) and the rejected alternative
"an fp32-first rule for GTX 16xx" of that entry. The rest of that entry stays.

1. A row of `eps` in `ep_catalog.yaml` can hold `precision_exclusions`: a list of `{precision, gpu_name_contains}`.
   A GPU whose name holds `gpu_name_contains` never gets `precision` by default. The row of `cuda` bars `fp16` for
   `GTX 16`.
2. `select_precision(execution_provider, artifact_keys, gpus)` drops each barred precision of a GPU in `gpus` from
   `precision_order`. A run uses one precision for all its GPUs, so one such GPU bars it for the run. With no `gpus`,
   the result does not change.
3. `recommend("performance")` gives `fp32` and no `prefer_nhwc` option when the chosen GPU is such a GPU.
   `node_plan()` of the pipeline runtime reads the GPUs of the run: the GPUs of the EP, or the GPUs of `device`.
4. A `precision` that a caller or a node gives is not changed. A caller can still select fp16 on a GTX 16 GPU.
5. [NV] That fp16 gives wrong output on the GTX 16 series (TU116, TU117) is not verified. A user reports it on a
   GTX 1650 with driver 621.47 and `cuda-cu13` 0.2.0: the pipeline runs and gives no keypoints. No `certify()` report
   gives the fact yet.

## Reason

The `<ep>:probe` check cannot see this fault. The probe model of `core/eps/_probe_model.py` has a float32 input and runs
with no precision option, so a pass there says nothing about fp16. The rule gives a working default now. A run with the
wrong default gives no error and no keypoints.

## Consequences

- Each GPU of a GTX 16 series gives up the speed of fp16 on `cuda`. fp16 on a GPU with no tensor cores is not measured
  to be faster. [NV]
- The `<ep>:video` check of `certify()` runs the default precision. On a GTX 16 GPU it now runs fp32, so a report no
  longer shows the fp16 fault. A check that runs fp16 on purpose, as a record, needs a new check name. That is a change
  of the certify report format, and `skellycertify` owns it: see [open-work.md](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/open-work.md).
- `entry_digest()` of the `cuda` row changes, so the stored verification results of `cuda` have a new key.
- Name matching holds the GTX 16 series only. Other TU117 and TU116 parts with other names (for example some Quadro and
  MX parts) keep fp16 until a report shows the fault.

## Evidence

Code: `select_precision()` and `_precision_order()` of `skellytracker/core/eps/recommendation.py`, `node_plan()` of
`skellytracker/core/pipelines/_runtime/sessions.py`, `run()` of `skellytracker/core/eps/_verify_child.py`. Tests:
`test_select_precision_gives_fp32_on_a_gtx_16_gpu` and `test_recommend_gives_fp32_for_a_gtx_1650` of
`skellytracker/tests/test_eps_recommend.py`.

## Alternatives rejected

- A hardware class for GTX 16 before `nvidia-cc75-r580`. Hardware classes choose EPs, not precisions, and the class
  would repeat each candidate.
- An fp16 step in the L3 probe. A bad fp16 would fail the whole pack and block fp32 use.
- Match by PCI device id. It needs a list of each TU116 and TU117 id, and it misses new ids.

## Open work

See [open-work.md](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/open-work.md).
