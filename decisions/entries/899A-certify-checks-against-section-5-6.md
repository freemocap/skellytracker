# 899A — The certify checks against section 5.6 of the format: 9 checks fail a rule

**Status:** evidence, 2026-12-09 (the audit that [ADR-2YJX](2YJX-report-format-1-9-0-and-the-option-setups.md) left open; PR: pending).

## Decision

This entry records an audit. It changes no check and no rule.

The audit read the code of each of the 80 entries of
`skellytracker/core/eps/certify_checks.yaml` against rules 1, 2, 3, 5 and 6 and the level rules of
section 5.6 of `report-format.md` of skellycertify. Rule 4 does not apply: the package has no setup
check. A test checks rule 7. Each of the 21 `record-only` entries states its `question` and its
`end` (rule 8).

1. **Nine checks fail a rule.** Each is a JPEG check of `core/decode/certification.py`:
   - Rule 1, the answer is the same on each system: `cpu_decode.rotation_0`,
     `cpu_decode.no_soi_refused`, `gpu_decode.no_soi_refused`,
     `pipeline.cpu_preprocess_no_frame_warning` and `pipeline.cpu_ep_auto_no_frame_warning`.
   - Rule 3, the check does not run a code path of the product: the four `preprocess_graph.*`
     checks of the label `cpu`. The product does not run the preprocess graph on the CPU EP.
2. **The doubts.** The audit could not decide these from the code:
   - Rule 1: the other CPU decode checks. Each is a round trip through one OpenCV wheel.
   - Rule 3: `jpeg-preprocess`, the `preprocess_graph_ep.*` checks and the AMD graph checks build
     the graph of the product, but they run it with fp32, with the output `pixels` and with host
     feeds. The product uses the plan precision, no `pixels` output and IO bindings.
   - Rule 5: a crash or a timeout of the child of the JPEG checks of the level `full` gives a
     reason code only to `<label>:jpeg`. The planned rows `<label>:jpeg:<name>` get no row.
   - Rule 5: on `directml`, two AMD checks can lose the device, and later checks run in the same
     child.
   - Level: `<label>:video` writes `speed_against_cpu` at the level `quick`.
   - Rules 1, 2 and 6 for three checks of the certify suite, and the composed summary sentence of
     a section.
3. No finding is against rule 6 for a check of `certify()`, and no child runs with no time limit.

## Reason

- [ADR-2YJX](2YJX-report-format-1-9-0-and-the-option-setups.md) left this audit as open work.
  Section 5.6 is newer than most of the checks.

## Consequences

- A change of a failed check needs its own entry: a name of a JPEG check is stable
  (`tests/test_decode_certification.py` holds the frozen list).

## Evidence

- [899A-certify-checks-against-section-5-6.md](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/evidence/899A-certify-checks-against-section-5-6.md)
  has the table of the 80 entries and each finding with its quoted line. The lines of this
  repository are of the commit `13a44483`. The lines of `report-format.md` are of the working tree
  of skellycertify of 2026-12-09, after its commit `7fdcbb0a`.
- A sub-agent read the code, one time. A second read checked the cited lines of the 9 failed checks
  and of the two findings of rule 5, and read the other findings. No test and no certify run ran,
  and no script made the table.

## Alternatives rejected

- A fix of each finding in the same commit. Four findings remove or change a check of the report,
  and the user decides those.

## Open work

[open-work.md](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/open-work.md)
