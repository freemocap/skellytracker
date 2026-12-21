# Z8Q8 — The sources rules and the research module go into the kit; `research/` is a module here

**Status:** accepted, 2026-12-02 (user).

## Decision

1. **Kit rules.** These rules go into the agents and ADR kit of freemocap/project, so that each
   repository takes them with `tools/kit_sync.py pull`. The kit block `sources` of `AGENTS.md`
   states them, after the block `decision-log`:
   - R1. An external document (a paper, a vendor page, a docs page, a README, a licence or a model
     card) gets a citation marker and an entry in a bibliography file. A measurement stays in a
     decision entry with its script. Code gets a full-SHA permalink.
   - R2. `references.bib` of the repository root and each decision log outside `research/` hold
     only the source of a published or decided thing. Research-only work goes in `research/`: its
     note, and its sources in `research/references.bib`. Only a file under `research/` cites an
     entry of that file. When the work of a note is decided, its sources move to the root file with
     the decision entry.
   - R3. `research/` is a module. It has its own `AGENTS.md` and its own decision log
     `research/decisions/`.
2. **Kit files.** `CITATIONS.md`, `tools/check_references.py`, `tools/test_references.py` and
   `tools/tests/test_references_repo.py` become kit file units. `CITATIONS.md` is a new short kit
   text: the form of a marker and of an entry, and the checks. The kit also gives a research
   template (`research/AGENTS.md`, `research/README.md`, an empty `research/references.bib`). A
   repository copies it one time with the module template. Then it is repository text.
3. **The source of the two tools.** The kit takes the copy of the root of freemocap/project, not the
   copy of upstream `development`. The kit copy has three changes:
   - The folder names of the checkouts of that workspace (`utils` and five repository names) leave
     the code. `skipped_folders` in the new table `[check_references]` of `kit.toml` gives them. A
     kit unit must hold no repository name.
   - The test of the walk lists no repository name.
   - The test value `{{Example Project}}` of the author becomes `{Example Project}`. A kit tool
     must hold no `{{`.
4. **The repository test.** `tools/tests/test_references_repo.py` loses each part that only this
   repository has: a missing or empty bibliography file has no entries, and the full-SHA rule
   applies to each folder named `decisions`, also a module log.
5. **This repository.** `research/` is a module with `research/AGENTS.md`, `research/CLAUDE.md` and
   the log `research/decisions/`. The user gave the approval for this module log. The rules of a
   note move from `research/README.md` to `research/AGENTS.md`. `research/README.md` keeps the form
   of a note and the table of notes. The citation bullet of section 5 of `AGENTS.md` keeps only the
   rule of a package file. `skipped_folders` of this repository is `plans`, `intakes` and
   `research`, so `python -B tools/check_references.py` passes here.
6. **The value `NORMATIVE_DOCS`.** It names `../skellyspecs/model-sidecars/templates/`, where the
   templates are after the move
   ([ADR-S008](S008-specs-pin-and-links-to-skellyspecs.md)).
7. This entry changes item 1 of
   [ADR-S3VQ](S3VQ-citation-markers-for-external-documents.md): the three files are kit text now,
   not files of upstream that stay unchanged.

## Reason

- The user ruled R1 to R3 on 2026-12-02 for each repository, not only for this one.
- One copy of the tools in the kit is easier to keep correct than one copy in each repository.
- A research module keeps the research out of the read path of a task that reads the decisions. Its
  `AGENTS.md` loads when an agent works in the folder. A `README.md` does not load.
- The upstream tool reported each marker of a research note as unknown, and it read `plans/`. It
  printed 30 errors here. With `skipped_folders`, it prints 0.

## Consequences

- Each repository that takes the kit must add the two marker lines of the block `sources` and the
  table `[check_references]` of `kit.toml` before its next pull. It must also make `research/`.
- The copy in the root of freemocap/project stays separate. It has no `kit.toml`, so a change to it
  does not reach the kit copy.
- The new units wait for the kit commit. `tools/kit_sync.py check` does not check a unit with no
  hash in `[kit.hashes]`. The `pull` after the kit PR is merged adds their hashes.

## Evidence

- `python -B tools/check_references.py` in this repository: "4 references; 30 errors" before this
  change (24 from the notes of `research/`, 6 from `plans/`), "4 references; 0 errors" after
  (Python 3.13, standard library only).
- The difference of the two copies of `tools/check_references.py`: only the set `SKIP`. The copy of
  freemocap/project also skips `repos`, `.agents`, `.codex`, `utils` and five repository names. The
  difference of the two copies of `tools/test_references.py`: only the folder list of the walk test.

## Open work

- [open-work.md](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/open-work.md).
