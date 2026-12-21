# MY35 — The `record` check of an installed wheel, and the build file of a release

**Status:** absorbed into [`skellytracker/AGENTS.md#layout`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/AGENTS.md#layout), [`tools/write_build_info.py`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/tools/write_build_info.py), 2026-12-09 (user: "start with items 1 and 2" of the certification build list; skellycertify ADR-BDJ3; PR: pending).

## Decision

1. **The `record` check.** `_record_tree()` of `skellytracker/certification.py` is the `record`
   check of section 3.2 of the format 1.11.0. It hashes each file of `skellytracker/` that the
   `RECORD` list of the installed wheel holds. These give `tree_modified` true:
   - a file with another hash;
   - a missing file;
   - a file of the package folder that the list does not hold.
2. **What does not count.** A `__pycache__` folder, and a model file of `RECORD_IGNORED`
   (`skellytracker/core/model_zoo/**/*.onnx`). `RECORD_IGNORED` is the pattern of `ignored_in_code`
   of `certify-tree-rule.toml`: a test keeps the two equal. An installer lists a compiled file with
   no hash: the check does not hash it.
3. **When it runs.** Only for an installed wheel: the `RECORD` list holds
   `skellytracker/certification.py`. A checkout and an editable install use `git`. A frozen
   application does not run it.
4. **The commit of an installed wheel.** `COMMIT` of `skellytracker/_build_info.py`, else the commit
   of the PEP 610 record of an install from a git URL, else null.
5. **This changes item 4 of [ADR-C15Y](C15Y-certify-format-1-11-0-tree-rule-and-pair-check.md).** An
   install from a git URL now has `tree_check` `record`, and `tree_modified` false when the files
   agree. The installer builds such an install from a clone of the commit. With the build file,
   `TREE_MODIFIED` also counts: true gives true, and null gives null when the files agree.
   `build-file` stays for the build file with no `RECORD` list. The other rules of ADR-C15Y stay as
   [`skellytracker/AGENTS.md`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/AGENTS.md#layout) states them.
6. **The build file.** `tools/write_build_info.py` writes `skellytracker/_build_info.py` with
   `COMMIT` and `TREE_MODIFIED = False`. It deletes an older file first. It writes no file and exits
   1 when `git status` shows a change or a new file, or when the package folder holds a file that
   git ignores, with the exception of a `__pycache__` folder. The release workflow
   `.github/workflows/flit_publish_to_pypi.yml` runs it before `flit build`.

## Reason

- A report of an installed wheel was not valid evidence: an install from a git URL gave
  `tree_modified` null, and the build file gave `tree-not-checked` (skellycertify ADR-BDJ3).
- A release wheel from PyPI has no PEP 610 record. Only the build can give its commit.
- flit puts each file of the package folder in the wheel, also a file that git ignores. Thus the
  tool refuses such a file, and the wheel holds the build file.

## Consequences

- The check of the tool is stricter than the tree rule: a changed doc also stops a release build.
- An sdist of `flit build` does not hold the build file, because git ignores it. A wheel that an
  installer builds from the sdist has no commit, and its report has the reason `no-commit`.
- The `record` check reads each file of the package folder in each certify run.
- A frozen application still gives `tree-not-checked`. It needs the `manifest` check.

## Evidence

- One real install, 2026-12-09, Windows 11, uv 0.13.7, Python 3.13: a clean clone of the commit of this entry, the
  build file from `tools/write_build_info.py`, a wheel from `uv build --wheel`, and an install with `uv pip install`
  into a new environment. `_commit()` gave the commit, `tree_modified` false and `record`, with no evidence reason,
  in 0.09 s. After one added line in an installed file, it gave true and `modified-tree`. One run of each. No
  script: the steps are these commands. An install with `pip` and an install from a git URL did not run.
- The test
  `test_the_record_check_of_an_installed_wheel_proves_the_tree` of
  `skellytracker/tests/test_certify.py` runs it on a temporary package folder with a fake file list.
- `tools/tests/test_write_build_info.py` runs the tool on a temporary git checkout.

## Alternatives rejected

- The tree rule in the build tool. The rule is in the package, and no file in `tools/` imports the
  package. The release workflow installs only flit.
- The rule file `certify-tree-rule.toml` in the wheel, for the ignored patterns. The check needs one
  pattern of it, and a test keeps that pattern equal.

## Open work

[open-work.md](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/open-work.md)
