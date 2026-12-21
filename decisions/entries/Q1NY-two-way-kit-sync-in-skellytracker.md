# Q1NY — This repository takes the two-way kit sync: tools/kit_sync.py, kit.toml and the kit units

**Status:** accepted, 2026-11-23 (user; PR: pending).

## Decision

This entry supersedes [ADR-P3NK](P3NK-bootstrap-kit-in-freemocap-project.md) and
[ADR-2XW6](2XW6-process-entries-consolidation.md) in full. "Section N" is a section of the root
[`AGENTS.md`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/AGENTS.md#repository-instructions).

1. **Two-way sync.** This repository takes the agents and ADR kit of freemocap/project with
   `tools/kit_sync.py` (`check`, `pull`, `propose`) and a repo-owned `kit.toml`.
   [Section 5](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/AGENTS.md#5-decision-log)
   states the kit-text and line-end rules and the kit paragraph. `tools/sync_bootstrap_kit.py` and
   its test are deleted. This replaces P3NK items 2, 3 and 4.
2. **The kit is a hub.** The kit also takes the rules of other repositories. The 2XW6 rule "The kit
   keeps no rule that skellytracker does not state" goes. A kit rule applies here only when a `pull`
   brings its unit.
3. **Values.** The values of the check tools are in the tables of `kit.toml`, not in the tools: the
   module logs, the old log folder, the target branch, the limits, the allowed addresses, the link
   folders, the golden paths and the other-systems exemptions.
4. **Skills.** The kit skill [`commit-files`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/.claude/skills/commit-files/SKILL.md) gives the
   steps before a commit. [`stack-commit`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/.claude/skills/stack-commit/SKILL.md) keeps only the
   rules that `commit-files` does not hold. Both apply to each commit.
5. **Kept rules of P3NK.** The kit stays in `agents-and-adr-process/` of freemocap/project (section 5).
   `tests/test_agents_and_adr_kit.py` of freemocap/project holds the tests that read only the kit:
   the kit decision log, the kit with two module logs, and no placeholders in the kit tools. A
   workflow of that repository runs them on each push and PR. Each decided entry that links to the
   old kit folder keeps its link repair to a full-SHA permalink in freemocap/project. A plain-text
   path in an older entry stays.
6. **Kept rules of 2XW6.** The [Rules](../README.md#rules) and the
   [Rules](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/.claude/skills/change-decision-log/SKILL.md#rules) of the skill state the read
   rules, the absorb documents, the restatement, the status changes and the citation forms. The
   [workflow](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/model-sidecars/model-addition-workflow/README.md#model-addition-workflow) is
   normative. Section 5 states the entry, ID, citation, commit-subject, module-log, spec-log,
   tool, script and kit rules. [Section 6](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/AGENTS.md#6-git-rules) states `plans/` and the
   attribution rule. The proposal rules are in
   [`propose-sidecar-change`](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/.agents/skills/propose-sidecar-change/SKILL.md#propose-a-sidecar-spec-change)
   and [`specs/model-sidecar/AGENTS.md`](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/model-sidecars/AGENTS.md#sidecar-rules). The
   docstring of each check tool and of `kit_sync.py` states the rules that it checks. The
   [top](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/AGENTS.md#repository-instructions) of `AGENTS.md`, [Section 2](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/AGENTS.md#2-skills)
   and [Section 1](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/AGENTS.md#1-purpose) state the instruction files, the modules, the skills
   and the plan. [Section 8](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/AGENTS.md#8-private-data) states the private-data rules and the
   exporter permalinks. The workflow [Rules](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/model-sidecars/model-addition-workflow/rules.md#rules),
   [User decisions](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/model-sidecars/model-addition-workflow/rules.md#user-decisions) and
   [Sources](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/model-sidecars/model-addition-workflow/rules.md#sources) state the rest of
   FDTD. These 2XW6 rules no heading states, so they stay here as text:
   - `--new` draws each valid new ID with the same probability.
   - No stub stays at an old path. A moved file gets its links repaired. `evidence/` stays in the
     log folder. A decided entry gets only its link repairs and one link-repair `_Edited` line.
   - The split checker with its manifest and its test, and `next_number_timing.py`, are scripts in
     [`decisions/scripts/`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/scripts). Each other file in `tools/` is a tool.
   - `noreply@anthropic.com` stays on the private-data allowlist. `verbose: true` shows the output
     of the attribution hook.
   - A new implementation-stage item goes in the not-started stage that it belongs to, or in a new
     stage before the release stage. A done plan item is removed
     ([Step 7](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/.claude/skills/implement-sidecar-section/SKILL.md#step-7-update-the-traceability)).
     The rules of the coverage note are complete: the note is retired
     ([ADR-Z0CC](Z0CC-exporter-coverage-measurements.md)).
   - The absorb-document rule is now kit text, with the normative documents of this repository as a
     value. The core-file and old-heading rules stay repository text.
7. **Rulings of the user, 2026-11-23.**
   - Each environment runs Python 3.13. The bundle tool keeps its import of the kit check tools,
     also through `tools/kit_config.py` and `tomllib`.
   - Local rules are never lost. A block takes the kit text, and each local rule, sentence and
     citation stays as repository text directly after the block. A local rule that contradicts a
     block keeps the block in `[sync] skip`. A check tool that would lose a check is skipped.
   - `[sync] skip` holds the two workflow files: the user owns `.github/workflows/`.
   - A link to a deleted file becomes code text, a link repair.
   - `RULES_ENTRY_LINK` links [ADR-0030](0030-no-private-data.md). `allowed_term_urls` holds the
     address of [ADR-Y14H](Y14H-certify-suite.md) item 12.
   - The other-systems rule is taken in a second pull, with the exemptions of `kit.toml` and a
     purpose comment in `tools/run_checks.py`.

## Reason

- The user: each repository that uses the kit must sync back to it and take its changes
  (freemocap/project ADR-B1QZ). The one-way tool held the values of this repository in code.

## Consequences

- `(decision 0001)` in a kit unit is the kit entry 0001, not
  [ADR-0001](0001-decision-log-and-agents-md.md) of this log.

_Edited 2026-12-16 (this PR): link repair._
