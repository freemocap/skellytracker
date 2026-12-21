# S008 — The pin of `skellyspecs`, relative links into it, and the rulings of 2026-12-02

**Status:** accepted, 2026-12-02 (user).

## Decision

1. **The pin.** The table `[skellyspecs_pin]` of `kit.toml` pins the commit of the sibling checkout
   `../skellyspecs` that this repository agrees with. `tools/skellyspecs_pin.py` checks the sibling
   checkout against the pin and clones it when it is not there. The doc tests check the pin. CI
   clones the sibling at the pin before the tests. A spec change lands in `skellyspecs` first. Then
   the pin moves here. This entry carries out item 1 of
   [ADR-2DJ8](2DJ8-spec-tools-with-no-package-import.md).
2. **Links.** A link from a file of this repository into the sidecar spec, the pipeline spec or the
   exporter guide is a relative link into `../skellyspecs`, in the folders `model-sidecars/`,
   `tracker-pipelines/` and `exporter-guide/`. The link check resolves it in the sibling checkout.
   This rule applies to each file, also to a decided entry: the change of such a link is a link
   repair.
3. **Entry limit.** `entry_limit` of `[check_decision_log]` is 6,500. A link into the sibling
   checkout is about 11 characters longer than the link that it replaces.
4. **The exporter guide moved on 2026-12-02**, with the two specs, before an exporter test run.
   `skellyspecs` owns it. This entry changes the timing of item 5 of
   [ADR-x64y](x64y-draft-exporter-guide-folder.md) and of
   [ADR-G682](G682-exporter-guide-rulings-of-2026-11-23.md). Do not change the guide here.
5. **Worktrees.** More than one worktree is permitted for work that runs in parallel. Remove a
   worktree and its branch when its work is on the working branch. Examine the list of worktrees
   and branches at intervals, and remove each one that is done. This entry changes item 4 of
   [ADR-6Z51](6Z51-working-branch-upstream-merge-and-old-tracker.md).
6. **One PR.** The work of the working branch goes to upstream `development` as one PR, not as a
   stack of PRs. The PRs #81 and #79 of freemocap/skellytracker are closed: the working branch holds
   their content.
7. **Hugging Face roots.** A sidecar root on Hugging Face is not a part of 2.0.0. Its owner and its
   design are decided later.
8. **The three folders stay until the next commit.** `specs/model-sidecar/`, `specs/pipeline/` and
   `specs/draft/exporter-guide/` are deleted here in the commit that changes the tools and the tests
   to the sibling checkout. Until then they are copies that nobody changes.

## Reason

- A full-SHA link to GitHub was examined first. It made 32 decided entries longer than 10,000
  characters at most, and the repository of the freemocap organization does not exist yet.
- A relative link follows the pinned text, and the link check tests its anchor.
- The user wants the limit near 6,000. 6,500 is the smallest round value that passes, and it is the
  value of `skellyspecs`.

## Consequences

- A relative link into the sibling checkout does not work on GitHub.
- The doc tests fail on a system with no checkout at `../skellyspecs`. The message gives the
  command that makes it.
- `repository` of the pin names the fork of the user until the freemocap organization has the
  repository. The value changes then.
- A PR of one piece is large. Its review needs a guide to its parts.

## Evidence

- [`s008_relink_to_skellyspecs.py`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/scripts/s008_relink_to_skellyspecs.py) changed 1,497 links
  in 141 files. It checked each new target against the tree of `skellyspecs` at
  `cf6dcc23b87952e7bdb1ed3be785b93f7b8dd8bd`: each file is there, and each anchor is a heading of
  its file.
- With the relative links, 17 entries are longer than 6,000 characters. The longest has 6,390
  (`tools/check_decision_log.py`, kit commit `fec4d0fa`).
- With full-SHA links, 32 entries were longer than 6,000, and the longest had 10,191.

## Open work

See [open-work.md](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/open-work.md).
