# S3VQ — Citation markers and `references.bib` for external documents; the DLC entries go to `DLC-Exporter`

**Status:** absorbed into [`AGENTS.md#5-decision-log`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/AGENTS.md#5-decision-log), [`SKILL.md#rules-of-this-repository`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/.claude/skills/change-decision-log/SKILL.md#rules-of-this-repository), [`research/AGENTS.md#research-notes`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/research/AGENTS.md#research-notes), [`test_references_repo.py`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/tools/tests/test_references_repo.py), 2026-12-02 (user).

## Decision

1. **The files of upstream.** This repository takes `CITATIONS.md`, `tools/check_references.py` and
   `tools/test_references.py` of upstream `development` (commit `d683dda4`), unchanged. They are not
   changed here. `CITATIONS.md` is not in Simplified Technical English. `tools/test_references.py`
   stays in `tools/`, where upstream has it.
2. **One register for each kind of source.** An external document (a paper, a vendor page, a docs
   page, a README, a licence or a model card) gets a citation marker and an entry in a bibliography
   file. A measurement stays in a decision entry with its script. Code stays a full-SHA permalink.
   A package file keeps the form of the Sources rule of the model addition workflow.
3. **Research apart from decisions.** `references.bib` and a decision entry hold only the source of
   a published or decided thing. Research-only work goes in `research/`: its note, and its sources
   in `research/references.bib`. Only a file under `research/` cites an entry of that file. When the
   work is decided, its sources move to `references.bib` with the decision entry.
4. **The check.** `tools/tests/test_references_repo.py` runs the upstream tests and the upstream
   parser on the tracked files. It adds these rules: a key is in one bibliography file only, a file
   outside `research/` cites no entry of `research/references.bib`, an entry that a file under
   `decisions/` cites pins a full SHA when its URL is on GitHub, and a marker group closes on its
   line.
5. **Old text stays.** No decided entry and no research note of before this entry changes. A new
   entry and a new note use the markers.
6. **The upstream entries.** `references.bib` of upstream has 64 entries. The 32 entries that only
   the DLC files of upstream cite go to the repository `DLC-Exporter`, with a copy of the three files
   of item 1. Of the other 32, 28 are sources of research-only work and go in
   `research/references.bib`: 21 on object pose from a 3D model, and 7 on MediaPipe hand and pose
   models. 4 stay in `references.bib`: three commits of skellytracker and the TensorRT page of ONNX
   Runtime. This changes item 2 of
   [ADR-6Z51](6Z51-working-branch-upstream-merge-and-old-tracker.md) for the four citation files:
   the branch now has them.

## Reason

- The upstream method is better where this repository had no form: papers and vendor documents.
- It is weaker for code and has no form for a measurement: 6 of its GitHub URLs pin a commit.
  Thus each kind of source keeps the stronger form.
- The PR to upstream then does not delete the citation work of upstream.

## Consequences

- The upstream command `python -B tools/check_references.py` reads the file system. Here it also
  reads the ignored folder `plans/`, and it skips each folder named `evidence`. The doc test is the
  check of this repository.
- No file of this branch cites one of the 32 entries that stay. 31 of them are cited only from
  files of `sfn26` that the branch does not have. One, `ortTensorRTProfiles`, is cited from the
  upstream `README.md` and `onnx_session.py`, which this branch has in its own form with no marker.
- The upstream notes that the 28 research entries belong to are not in this repository:
  `stl-tracker-research.md`, `GPU_HANDS_FEASIBILITY.md` and `TRACKER_COMPOSITION.md`.
- The upstream tool reads only the `references.bib` of the root. It reports a marker of a research
  note as unknown. The doc test reads the two files.

## Evidence

- The citing files of each key, from the marker pattern of `tools/check_references.py` on the tree
  of `d683dda4`: 32 keys are cited only from paths that hold `dlc`; 21 only from
  `rearchitecture-docs/`; 11 from the root documents and the tracker code of `sfn26`.
- In `DLC-Exporter`, `tools/check_references.py` prints "32 references; 0 errors", and the 8 tests
  of `tools/test_references.py` pass (Python 3.13, standard library only).
- ruff 0.17.5 with the rules of this repository reports one finding in the upstream tool, `PERF401`.
  `pyproject.toml` has a per-file ignore for it.

_Edited 2026-12-02 (this PR): link repair._
