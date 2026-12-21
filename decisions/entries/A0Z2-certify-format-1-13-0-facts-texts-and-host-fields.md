# A0Z2 — Certify format 1.13.0: facts of a failure, texts for the person and host fields

**Status:** absorbed into [`skellytracker/AGENTS.md#layout`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/AGENTS.md#layout), [`REASON_CODES.md#texts-for-the-person`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/REASON_CODES.md#texts-for-the-person), [`REASON_CODES.md#facts-of-a-failure`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/REASON_CODES.md#facts-of-a-failure), 2026-12-14 (user; PR: pending).

## Decision

1. `certify()` and the certify suite write the format `skellycertify.report/1.13.0-alpha.2`. The
   format is `certify-reports/report-format.md` of `skellyspecs`.
2. A check with the result `fail` has `facts`. `_move_facts()` of `skellytracker/certification.py`
   moves these values from `numbers` at the end of the run: `error`, `hresult`, `errno`, `code`,
   `exit_code`, and the index of the first item that failed as `failed_index`. A fact with no value
   is absent. Each other check keeps these values in `numbers`.
3. `failure_facts` of `core/eps/certify_checks.yaml` lists the facts of each check. A test fails when
   a check writes a fact that its entry does not list.
4. The table "Texts for the person" of `REASON_CODES.md` gives one text for each code of a check. A
   text that starts with `A note for the team` gives no row in the report. A test fails when a code
   has no text.
5. The table `Checks that did not pass:` of the suite has the columns `Package`, `Module` and
   `Reason`. `Reason` is the text of item 4. Identical rows are one row. A code with no text shows as
   `did not pass a check`.
6. `host.os` has `key`, for example `windows-11-x86_64`, and `distro`, the `ID` of a Linux
   distribution. Each item of `host.gpus` has `driver_stack`
   ([ADR-QV2Y](QV2Y-driver-stack-of-each-gpu-in-probe-host.md)).
7. `summary` has no item of the group `codec`.

## Reason

- The facts and the measurements were in one object. A reader could not tell which number gives the
  cause of a failure.
- A person read reason codes such as `box-differs`. freemocap already reads a table with the header
  `Code` and `Text for the person` from the `REASON_CODES.md` of each package.
- The relay of `skellycertify` refuses a whole report that has an item of the group `codec`
  (`SUMMARY_GROUPS` of `relay/src/report.js`). The format does not require these items.

## Consequences

- A reader that takes `error`, `exit_code` or `failed_frame` of a failed check from `numbers` must
  read `facts`.
- The suite table does not show the check name and the result. The JSON block holds them.
- The package has no `certify-templates.toml`. The format keeps the old list valid until that file
  exists. The two open parts are in [`open-work.md`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/open-work.md#certification-build-list).

## Evidence

The code of freemocap that reads the table (`code_texts()` of
`freemocap/system/certify/report_file.py`) gives the same 74 texts as `person_texts()` of the suite.
The OS key of Linux and of macOS ran on fakes only. They are not verified until a certify report
gives them.
