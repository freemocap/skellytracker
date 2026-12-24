# EB5Y — The quick CI set on each push and the full set on each upstream PR

**Status:** absorbed into [`AGENTS.md#3-install-and-test`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/AGENTS.md#3-install-and-test), 2026-12-14 (user; PR: pending).

## Decision

1. Each push to each branch runs the quick set: `lint.yml`, `secrets.yml`, `tests-fast.yml` and the
   EP pack jobs of `ep-pack.yml` on Linux and on Windows. A branch name selects no set: the named
   branches of the user and the agent branches of Claude Code get the same set.
2. A PR to `development` or `main`, and a manual run, also run the full set: `tests-full.yml` (the
   video tests and the frozen app) and the EP pack job on macOS. Before this entry, `tests-full.yml`
   ran only on a PR to `main`, and the macOS job ran on each push.
3. The person runs the full set by hand on the working branch before its upstream PR.
4. Each of these workflows cancels its older run of the same branch or PR (`concurrency` with
   `cancel-in-progress`).
5. A PR from an agent branch into the working branch of the fork needs a pass of the quick set. The
   push of the agent branch runs it on the head commit of the PR. A rule of the fork makes it a
   required check; that rule is a setting of GitHub, not a file of this repository.

## Reason

- In 9 of 11 runs of `ep-pack.yml` on 2026-12-09 to 2026-12-14, GitHub had no free macOS runner and
  cancelled the macOS job after 15 minutes. The job then marked the run as failed, also when Linux and
  Windows passed. The two runs that got a runner took about one minute.
- The PRs of this repository go to `development`, so the full set did not run on them.

## Consequences

- A change that breaks only macOS shows at the PR or at a manual run, not at the push.
- The quick set holds no video test and no macOS job.
- The upstream branch rules of freemocap (required checks before a merge into `development`) are
  settings of that repository, not files here.

## Evidence

The run list of the fork, `gh run list --workflow ep-pack.yml`, read on 2026-12-14: 13 runs, 9
cancelled macOS jobs with no runner ("The job was not acquired by Runner of type hosted even after
multiple attempts"), 2 passes, 2 still queued.
