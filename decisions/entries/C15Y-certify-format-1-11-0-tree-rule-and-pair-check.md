# C15Y — The certify report of format 1.11.0: the tree rule, `tree_check` and `tree_rule`, and the pair check `<label>:pair`

**Status:** absorbed into [`skellytracker/AGENTS.md#layout`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/AGENTS.md#layout), 2026-12-09 (user; skellycertify ADR-BDJ3 and ADR-J96E; PR: pending).

## Decision

1. **Format.** `certify()` and the certify suite
   `skellytracker/tests/certify_suite/certify_platform.py` write `skellycertify.report/1.11.0`.
2. **The pair check.** The roll-up check of an EP on a GPU is `<label>:pair`. It was `<label>`.
   `<label>` stays the label of the pair: the key of `details.eps`, `details.skipped` and
   `details.checks` of the plan, and the value of `check_label()`.
   `skellytracker/core/eps/certify_checks.yaml` has the entry `<label>:pair`. No entry is one
   placeholder alone.
3. **Older stored reports.** A report of the format 1.10.0 or earlier names the pair check `<label>`.
   `_prune_reports()` reads `<label>:pair` and `<label>` as the same pair. `quick-checks.json` holds
   no check name, so it does not change. The reviewed rows of
   `skellytracker/core/eps/ep_evidence.yaml` hold no check name. They do not change.
4. **`package.tree_check`.** `_commit()` of `skellytracker/certification.py` gives it:
   - `build-file` for the values of `skellytracker/_build_info.py`;
   - `none` for an install from a git URL (the PEP 610 record), with the commit of the record and
     `tree_modified` null, because no check of the installed files ran;
   - `git` in a checkout;
   - `none` with no git, in a frozen application and when a git call fails.
5. **`package.tree_rule`.** Only for `git`: the sha256 of `certify-tree-rule.toml` as the commit
   holds it, or null when the commit has no valid rule file.
6. **The tree rule in a checkout.** `_git_tree()` replaces `git status --porcelain`, in
   `certify()` and in section 1 of the certify suite. It runs the three git calls of the kit and
   `_judge()`, the tree rule of section 3.2 of the format:
   - A change of a path that no pattern of `allowed` matches is a change of code, also a change of
     the rule file.
   - An ignored file in a code root is a change of code, unless a pattern of `ignored_in_code`
     matches it.
   - A commit with no valid rule file gives `tree_modified` null.
   - A rule file that the commit holds and the tree does not gives true.
7. **The rule file.** `certify-tree-rule.toml` in the repository root holds the block
   `kit:certify-tree-rule` and the table `[repo]` of skellytracker:
   - `code_roots = ["skellytracker/"]`.
   - `ignored_in_code = ["skellytracker/core/model_zoo/**/*.onnx"]`: a model file is not code. Its
     sha256 check at load covers it.
   - skellytracker has no generated `_version.py`: bumpver writes the version into
     `skellytracker/__init__.py`. `_build_info.py` is not in `ignored_in_code`. With that file,
     `_commit()` does not run git.
8. **Evidence reasons.** `tree-not-checked` when `tree_modified` is false and `tree_check` is not
   `git`, `record` or `manifest`. `modified-tree` when `tree_modified` is not false.
9. **`certify_spec`.** The value of `certify_spec` in `kit.toml` changes to
   `skellytracker/core/eps/certify_checks.yaml` with the kit pull that brings the
   `check_other_systems.py` that reads the YAML list. The tool of the current kit pin reads
   Markdown code spans.

## Reason

- skellycertify ADR-BDJ3 decides the format 1.11.0: a `false` of `tree_modified` that no check of
  the run proved does not give valid evidence.
- skellycertify ADR-J96E decides that a name of the list of check names is never one placeholder
  alone, and that the pair check of skellytracker is `<label>:pair`.
- `git status --porcelain` counts each change, also a change of a doc or of a model file. The tree
  rule counts only a change of code.
- The record of an install from a git URL shows the commit at the install. A file can change after
  the install. Without a `record` check, the package does not know.

## Consequences

- freemocap reads the pair check by its name. `rollup` of `freemocap/system/certify/quick_check.py`
  looks for the row named `<label>`. It must also read `<label>:pair`.
- A report of an install from a git URL and a report of a frozen application are not valid evidence
  until a `record` or a `manifest` check exists.
- Until the kit pull fills the block `kit:certify-tree-rule`, the rule file is not valid. A report
  of a checkout then has `tree_modified` null.

## Evidence

- The 63 cases of `certify-tree-rule-cases.toml` of the kit (version 3) pass through `_judge()`,
  without the case `no-rule`. The test `test_the_tree_rule_passes_each_shared_case_of_the_kit` of
  `skellytracker/tests/test_certify.py` runs them after the kit pull. The case `no-rule` is a case
  of `_git_tree()`: `test_the_tree_rule_in_a_git_checkout_judges_code_only` runs it.

## Alternatives rejected

- `tree_modified: false` with `tree_check: none` for an install from a git URL. The package does
  not know the state of the installed files, and the user asked for no `false` without a check.
- A copy of the kit block in `certify-tree-rule.toml` now. The pull then refuses the block when the
  kit text changes first. Only the two marker lines go in now.
- A new name for `check_label()`. The label stays the key of `details.eps`, and freemocap calls
  the function.

## Open work

[open-work.md](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/open-work.md)
