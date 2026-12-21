# EY9R — Nine JPEG checks go from `certify()`, and each planned JPEG check always has a row

**Status:** absorbed into [`skellytracker/AGENTS.md#layout`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/AGENTS.md#layout), 2026-12-09 (user: "yes, remove them and fix the crash defect"; the findings of [ADR-899A](899A-certify-checks-against-section-5-6.md); PR: pending).

## Decision

1. **Nine checks go.** `run_jpeg_certification()` of `skellytracker/core/decode/certification.py`
   no longer runs these checks, and `certify()` writes no row `<label>:jpeg:<name>` of them:
   - `cpu_decode.rotation_0`;
   - `cpu_decode.no_soi_refused` and `gpu_decode.no_soi_refused`;
   - `pipeline.cpu_preprocess_no_frame_warning` and `pipeline.cpu_ep_auto_no_frame_warning`;
   - `preprocess_graph.yolox_person`, `preprocess_graph.yolox_person_mixed_sizes`,
     `preprocess_graph.rtmw_wholebody133` and `preprocess_graph.rtmw_wholebody133_mixed_sizes`.
2. **The rule for a check.** A check whose answer is the same on each system is a test of the
   package. It is not a check of `certify()`. A check must run a code path of the product (rules 1
   and 3 of section 5.6 of the format of skellycertify).
3. **One exception to the stable names.** A check name stays stable: a later release adds names,
   and does not rename or remove a name. This entry removes the nine names before the 2.0.0
   pre-release. The reviewed rows of `ep_evidence.yaml` record the pair check, and a JPEG check
   never changes the pair check, so each row stays valid.
   A later removal needs its own entry.
4. **The counts.** `CHECK_NAMES` has 57 names. The label `cpu` has 16 JPEG checks, a label of
   `cuda` or `trt-rtx` has 28, and a label of an AMD EP has 15 (13 on an integrated GPU on
   `directml`). The one check that runs on the EP of each label is `pipeline.repeat_equal`.
5. **A row for each planned check.** When the JPEG checks of a label of the level `full` give no
   result, each check `<label>:jpeg:<name>` that the plan counted has a row `not-run`, with the
   reason code of `<label>:jpeg`. This applies when the run of the label cannot start, when the
   person cancels, and when the child crashes or does not return in its time limit.

## Reason

- The audit of [ADR-899A](899A-certify-checks-against-section-5-6.md) found that the nine checks
  fail rule 1 or rule 3 of section 5.6: five give the same answer on each system, and four run the
  preprocess graph on the CPU EP, which the product does not do.
- Before item 5, one child that did not return removed up to 28 rows that `certify_plan()` counted
  in `total`, with no reason code.

## Consequences

- The tests of the package keep what the checks tested: `tests/test_decode_cpu.py` and
  `tests/test_decode_nvidia.py` (a buffer with no SOI marker), `tests/processing/test_preprocess_graph.py`
  (the graph on the CPU EP) and `tests/pipelines/test_gpu_preprocess.py` (the two warnings).
- A report before this change can hold the nine rows. A reader ignores them.
- The JPEG certification on the label `cpu` builds no session on the CPU EP for a graph.

## Evidence

- `skellytracker/tests/test_decode_certification.py` holds the frozen list of the 57 names and the
  counts of item 4.
- The test `test_the_full_level_keeps_the_ep_checks_when_a_child_ends_or_the_video_check_does_not_pass`
  of `skellytracker/tests/test_certify.py` checks item 5 for a child that does not return.
- No real certify run ran with this change.

## Alternatives rejected

- The nine checks as `record-only`. A record of an answer that does not change gives no fact.
- No row for a check that did not run. The report then does not agree with `total` of the plan.

## Open work

[open-work.md](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/open-work.md)
