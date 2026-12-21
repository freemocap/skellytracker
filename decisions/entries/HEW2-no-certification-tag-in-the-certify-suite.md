# HEW2 — The certify suite reads no certification tag

**Status:** absorbed into [`certify_platform.py`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/tests/certify_suite/certify_platform.py), 2026-12-09 (user: "do the tag fix"; PR: pending).

## Decision

1. The check `suite:checkout:checkout` of section 1 of the certify suite
   `skellytracker/tests/certify_suite/certify_platform.py` reads no git tag. It is `pass` when the
   tree rule gives a clean tree. Else it is `record-only` with `modified-tree`.
2. The reason code `no-tag` goes. The fact `tag` of `details.suite.sections.checkout.details` goes.
3. The summary line of section 1 starts with the first 12 digits of the commit.
4. `CERTIFY.md` tells the person to clone the repository at the commit that the project names.

## Reason

- A run needs no certification tag: a report is valid when it records the version and the commit
  of each package ([ADR-P0JZ](P0JZ-certify-contract-in-each-package.md) item 4). The contract of
  skellycertify has no rule for a tag.
- With the tag lookup, each run on a commit with no tag gave `record-only` for a check that found
  no problem.

## Consequences

- A report of the suite before this change can hold `no-tag` and the fact `tag`. A reader ignores
  them.

## Evidence

- The test `test_section_1_reads_the_commit_and_the_state_of_the_tree_and_no_tag` of
  `skellytracker/tests/certify_suite/test_certify_platform.py`.

## Alternatives rejected

- The fact `tag` as a record with no reason code. No reader uses it, and the commit identifies the
  code.

## Open work

None.
