# Decision log

This log records the technical decisions for skellytracker that affect more than one module, with
their reasons and evidence. The [spec log](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/model-sidecars/decisions/README.md) holds the
decisions of the sidecar spec only ([ADR-GN3D](entries/GN3D-module-decision-logs.md)). The
[pipeline spec log](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/tracker-pipelines/decisions/README.md) holds the decisions of the pipeline spec
only ([ADR-3SF2](entries/3SF2-pipeline-spec-and-node-workflow.md)). Read this file before you change the spec, a sidecar, the
sidecar code, the agent instructions or the PR workflow. Also read [open-work.md](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/open-work.md). The
[Rules](#rules) tell you which entries to read.

Each entry gives the decision, its reason, the evidence (when there is evidence), the alternatives
rejected and a "Not repeated" section for pitfalls already found. Entries 0002 to 0012, here and in
the spec log, are backfilled. They record decisions made before this log existed, and they cite the original sources.
When a decision changes, add a new entry that supersedes the old entry in full. The body of a
decided entry changes only by the edits that the skill
[`change-decision-log`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/.claude/skills/change-decision-log/SKILL.md) allows. To write an entry,
load that skill and use [template.md](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/template.md).

## Index

### Active

These entries are `accepted`.

| # | Decision | Status |
|---|----------|--------|
| [P3Y5](entries/P3Y5-first-upstream-release-of-the-pipelines.md) | First upstream release of the pipelines: beside the old tracker, `cuda` pack for both, decoded frames only, no certify, check rule off by default | accepted |
| [0XW9](entries/0XW9-entry-points-layout-guard-test-and-session-code.md) | Entry points `detectors` and `pipelines`; `system/`, `metrics/`, `eps/` under an eager `core`; one `eps` guard test; new session code in `core/eps/` | accepted |
| [NHM3](entries/NHM3-phases-to-the-exporter-checkpoint.md) | Phase 0 and phase 1 to the exporter checkpoint; pre-release at the checkpoint; new code beside old; supersedes EM74 | accepted |
| [6Z51](entries/6Z51-working-branch-upstream-merge-and-old-tracker.md) | Working branch `dom/sidecars-pipelines-jpegs`; upstream `development` merged with `ours`; the old tracker stays, deletion stages on hold | accepted |
| [3KHA](entries/3KHA-fp32-default-on-gtx-16-with-cuda.md) | fp32 is the default precision on a GTX 16 GPU with `cuda` (`precision_exclusions`); replaces P1F3 item 12 | accepted |
| [M6R2](entries/M6R2-verify-never-reuses-a-failed-result.md) | `verify()` reuses a stored result only when it passed; a `verify-failed` pack verifies again with no `force` | accepted |
| [S008](entries/S008-specs-pin-and-links-to-skellyspecs.md) | Pin of `../skellyspecs` in `kit.toml`; relative links into it; entry limit 6,500; one PR upstream; more than one worktree permitted | accepted |
| [P1F3](entries/P1F3-hardware-probe-devices-and-multi-gpu.md) | Hardware probe fields; `free_vram`; `device_key`; default GPU by VRAM; a run splits its cameras across GPUs; no pre-Turing GPUs | accepted |
| [P0JZ](entries/P0JZ-certify-contract-in-each-package.md) | `certify(level)` in each package; reports to `skellycertify`; any recorded build is evidence; OS and EP layers | accepted |
| [21BK](entries/21BK-quick-check-local-pass-and-hand-in.md) | Quick check in a child process on the user's pipeline; local pass; hard failures; passive record; hand-in | accepted |
| [1N9Y](entries/1N9Y-ep-store-install-and-certification-consolidation.md) | Consolidation of MF2R: EP catalog, lock and store; download after the user accepts; the evidence file; the pass rule; links to the documents that state them | accepted |
| [0Q48](entries/0Q48-certify-suite-consolidation.md) | Consolidation of Y14H: the certify suite command, its sections in child processes, consent, privacy and the model files; the replaced items are listed | accepted |
| [6A1Y](entries/6A1Y-field-test-and-amd-eps-consolidation.md) | Consolidation of Z5X7 and XSE7: the field-test state and its opt-in, built-in `directml`, the `migraphx` ROCm packs and the Windows ML EPs | accepted |
| [4RWX](entries/4RWX-sessions-and-errors-consolidation.md) | Consolidation of D8DH: `core/errors.py`, the exit-code table, the ready rule, `build_session()` and no EP variables | accepted |
| [J4SH](entries/J4SH-pipeline-api-second-consolidation.md) | Second consolidation of the pipeline entries: links to the pipeline spec and the package docstrings, and the Python API text that they do not state | accepted |
| [4JAW](entries/4JAW-rulings-of-2026-11-23-on-sessions-the-certify-prompt-and-linux.md) | Thread counts and optimization level as session attributes; freemocap stores "do not ask again"; catalog sets `enable_cuda_graph`; Linux only through certify | accepted |
| [0GHT](entries/0GHT-python-3-13-in-each-environment.md) | Python 3.13 in each environment; `fill` requires `--root` and refuses the hand-over folder | accepted |
| [7F3E](entries/7F3E-older-python-only-in-the-export-environment-of-an-exporter.md) | An older Python only in the isolated export environment of an exporter; judge an ONNX file by its content, not by its export stack | accepted |
| [G682](entries/G682-exporter-guide-rulings-of-2026-11-23.md) | Exporter guide: its parts, the path source, the YOLOX and RTMW test run, and the Python 3.13 route of the OpenMMLab conversion | accepted |
| [Q1NY](entries/Q1NY-two-way-kit-sync-in-skellytracker.md) | The two-way kit sync with `kit_sync.py` and `kit.toml`; the kit is a hub; tool values in `kit.toml`; `commit-files`; supersedes P3NK and 2XW6 | accepted |
| [Z8Q8](entries/Z8Q8-sources-and-research-module-in-the-kit.md) | The sources rules and the research module go into the kit; kit copies of the citation tools from freemocap/project; `research/` is a module here | accepted |
| [X08T](entries/X08T-amd-eps-rocm-wheels-and-field-test-offer.md) | AMD: ROCm 10.2 wheels in the `migraphx` pack; no Windows ML `migraphx`; field-test EPs in the prompt | accepted |
| [41Z1](entries/41Z1-certify-format-1-13-0-facts-codec-items-driver-stack-and-templates.md) | Certify format 1.13.0-alpha.3: failure facts in `facts`, `codec` items, `host.os.key`, the driver stack, the template file `certify-templates.toml` | accepted |

### Proposed

These entries wait for a decision of the user. Section is the spec section of the change, or `none`
when the change has no one section. The spec change proposals of the sidecar spec are in the
[spec log](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/model-sidecars/decisions/README.md#proposed).

| # | Decision | Section | Status |
|---|----------|---------|--------|
| [ST6J](entries/ST6J-conformance-suites-of-skellyspecs-through-an-adapter.md) | The conformance suites of skellyspecs run through an adapter; the pin is in `pyproject.toml`; no import of skellyspecs | none | proposed |

The entries that are `rejected`, `superseded by XXXX`, `absorbed into <path>#<anchor>`,
`evidence; used by XXXX`, `evidence; replaced by XXXX` or `done` are in [historical.md](historical.md).
The entries that are `evidence` are in [evidence.md](evidence.md).

## Open work

The open work and the repository state are in [open-work.md](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/open-work.md). The spec defects are
in the [open work of the spec log](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/model-sidecars/decisions/open-work.md). The
implementation-stage work is in the [implementation plan](../specs/sidecar-implementation-plan.md).

## Rules

<!-- kit:reading-rules -->
- Read the Active entries that apply to your task. Then you do not repeat a settled question. Before
  you make a measurement, scan the rows of `evidence.md` of each log, and read the entries that
  apply. Then you do not repeat a completed measurement. `evidence.md` and its entries are not in
  the read path. Read a Proposed entry only for work in its section, or when a skill
  tells you to. Read an entry of [historical.md](historical.md) only to find the reason for a
  decision.
- A decision that a document or code refers to must be in an entry. "This log" in an older entry or
  in the Rules means all logs.
- Delete an open-work item when the work is done. Put a dated fact in `open-work.md` or in an
  entry, not in `AGENTS.md`.
- Before you add or change an entry, a status or a row of a table, load the skill
  [`change-decision-log`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/.claude/skills/change-decision-log/SKILL.md). It gives the rules for
  each change to a log.
<!-- /kit -->

The rules of the block above that are only for this repository:

- A `proposed` entry is a spec change proposal that waits for a decision. The kit
  [template.md](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/template.md) says only that it waits for a decision.
- The section of a Proposed entry is a section of the spec. Read a Proposed entry only for spec
  work in its section, or when a skill tells you to.
- The sources of the rules of the block: `evidence.md` off the read path and the skill for each
  change ([ADR-FJG4](entries/FJG4-evidence-file-and-the-skill-for-log-changes.md)), the Proposed
  and historical reads ([ADR-Z05A](entries/Z05A-essential-decision-log-rules.md)), and "This log"
  means all logs ([ADR-2XW6](entries/2XW6-process-entries-consolidation.md)).
