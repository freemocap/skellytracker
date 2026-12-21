# 41Z1 — The certify report of format 1.13.0: failure facts, codec items, the OS key, the driver stack and the template file

**Status:** accepted, 2026-12-14 (user; the certification design of skellycertify, questions Q2 to Q10; item 7: the user chose the template rework of ADR-9BCA of skellyspecs; PR: pending). Items 4 and 5 are replaced by [ADR-QV2Y](QV2Y-driver-stack-of-each-gpu-in-probe-host.md) and [ADR-A0Z2](A0Z2-certify-format-1-13-0-facts-texts-and-host-fields.md), 2026-12-15 (user; the merge of `dom/sidecars-pipelines-jpegs`).

## Decision

1. **Format.** `certify()` and the certify suite write `skellycertify.report/1.13.0-alpha.3`. The
   suite keeps `REPORT_SCHEMA` equal to `SCHEMA` of `skellytracker/certification.py`.
2. **Failure facts.** A check that fails writes its failure facts in `facts`, not in `numbers`
   (rule 9 of section 5.8 and section 5.9 of the format). `_failure_facts()` moves `error`,
   `hresult`, `errno`, `code` and `exit_code`, and writes `failed_frame` and `failed_repeat` as
   `failed_index`, and so does `first_unequal` of ADR-A0Z2. A fact with no value is not written. A row with a reason writes these facts too,
   whatever its result (from 1.13.0-alpha.3; ADR-A0Z2 moves them for `fail` only). A row with no reason that is not `fail` keeps these values in `numbers`. The
   child of a check still gives them in `numbers`. Each entry of
   `skellytracker/core/eps/certify_checks.yaml` names its facts in `failure_facts`, except
   `<check>:exit`. `<label>:pair` has the error facts, for a roll-up with the reason `raised`.
3. **`host.os.key` and `host.os.distro`.** `_os_key()` gives `<id>-<version>-<arch>` (section 3.10).
   The architecture is the native architecture of the CPU, so an x64 Python on Windows on Arm and a
   Python under Rosetta give `arm64`. Linux reads `ID` and `VERSION_ID` of `/etc/os-release`.
4. **The driver stack.** Replaced by ADR-QV2Y: `with_driver_stack()` of `core/system/host.py` sets it. `_driver_of()` gave `driver_stack` and the normal form of
   `driver_version` of each GPU: `nvidia` (also from the four-part Windows version), `wddm`,
   `rocm` and `apple`. The package reads no Mesa version and no Intel compute runtime version, so
   other Linux GPUs have no stack.
5. **Codec items.** Replaced by ADR-A0Z2: `summary` has no `codec` item until the relay of skellycertify accepts that group. A `codec` item followed each `gpu-jpeg` item, with the implementation `nvjpeg`.
   The CPU decode checks of the level `full` give a `codec` item with the implementation
   `libjpeg-turbo`. The code is in the history of `agent/certify-new-checks`.
6. **The template file.** `certify-templates.toml` in the repository root has an entry for each
   reason code of the package (failure-text.md of skellyspecs). The table "Texts for the person" of
   `REASON_CODES.md` (ADR-A0Z2) stays: freemocap reads it.
   `skellytracker/tests/test_certify_templates.py` runs the checker of skellyspecs on it.
7. **Fixed reason codes.** A reason code is lower case (section 5.2 of the format, ADR-9BCA of
   skellyspecs). `_fixed_reason()` gives the code of each row of the report and of the suite: a code
   of `REASONS` of the JPEG certification gets `-` in place of `_`, and the class name of an
   exception becomes the common code `raised`, with the class name as the fact `error`.
   `catalog-<ExceptionClass>` and `cleanup-<ExceptionClass>` of the suite become `catalog-raised`
   and `cleanup-raised`. `error_code()` of `core/errors.py` gives a name of the type `class-name`.
   The template file has no entry for an exception class.

## Reason

- The certification design of skellycertify makes failure issues from the facts, the codec items
  and the driver stack. The user accepted it on 2026-12-14 and asked for the latest format.
- A fact is not a measured number. A failure issue groups reports by its facts.

## Open work

1. A log window of each failed check needs skellylogs and a data folder: a decision of the user.
2. The pin of `../skellyspecs` in `kit.toml` moves to the commit of the shared spec fixes when that
   commit is on the remote.
