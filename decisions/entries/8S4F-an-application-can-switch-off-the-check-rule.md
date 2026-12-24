# 8S4F — An application can switch off the part "a reviewed row or a passed quick check" of the check rule

**Status:** absorbed into [ONNX Runtime](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/AGENTS.md#onnx-runtime), [`gate.py`](../../skellytracker/core/eps/gate.py), [`exits.py`](../../skellytracker/core/eps/exits.py), [`core/eps/__init__.py`](../../skellytracker/core/eps/__init__.py), 2026-12-17 (user; PR: pending).

## Decision

This entry supersedes [ER5X](ER5X-check-rule-unclean-exits-and-coreml.md). It replaces item 3 of ER5X ("no
override"). The other items of ER5X stay: [ONNX Runtime](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/AGENTS.md#onnx-runtime),
[`gate.py`](../../skellytracker/core/eps/gate.py), [`exits.py`](../../skellytracker/core/eps/exits.py),
[`recommendation.py`](../../skellytracker/core/eps/recommendation.py) and
[`certification.py`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/certification.py) state them.

1. **Switch.** `skellytracker.core.eps.set_check_rule(enabled: bool)` switches the reason `quick-check-needed`
   on or off for the process. The default is on, and the default rule does not change. The switch has no
   environment variable and no argument of a run. With the switch off, `quick-check-needed` is no reason in
   `check_reason()`, `require()`, `rule_passes()`, `recommend()` (`needs_check`) and `status()` (`usable`,
   `devices`, `checks`). This applies also to the chip of `coreml`.
2. **Local failure stays.** The codes `quick-check-failed` and `unclean-exits` still stop the EP with the switch
   off. `recommend()` skips such a candidate, and a run on it is refused.
3. **Clear a failure.** `skellytracker.core.eps.clear_local_failure(execution_provider, device_key=None)` removes
   the failed row of `quick-checks.json` and the count of unclean exits of the EP, on one GPU or on each GPU of
   the EP. A passed row stays. An application calls it when the user chooses the EP again after a warning. With
   the switch off, the EP then runs. With the switch on, it needs a passed quick check or a reviewed row. Two
   more unclean exits mark it as failed again.
4. **Field-test EPs.** `recommend()` never gives a `field-test` EP. An application records the explicit choice
   of the user with `skellytracker.core.eps.opt_in_field_test(key)`, then installs with
   `install(plan_install([key], field_test=True))`. With the switch off, an opted-in `directml` runs with no
   quick check.
5. **Processes.** Each process that builds a session calls `set_check_rule()`. A `spawn` child does not
   inherit the switch.

## Reason

- User ruling, 2026-12-17: FreeMoCap with no certify URL file must work with no test. The project has no
  reviewed row for most GPUs yet, so the default rule stops each GPU EP until a quick check passes.
- A failure that this PC saw is a fact of this PC. It stays a reason with the switch off. The user can clear it.

## Consequences

- An application that switches the rule off can run an EP on a GPU that no person checked. The application
  must tell the user that an EP in a field test can fail.
- freemocap calls `set_check_rule(False)` in each process that builds a session when it has no certify URL
  file. Today this is the server process (the shared inference thread).

## Evidence

- `gate.check_reason()` is the one source of `quick-check-needed`. `require()`, `rule_passes()`, `recommend()`
  (`recommendation._candidate()`) and `status()` (`state._device_checks()`, `state._apply_check_rule()`) read it.
- Tests: `test_with_the_check_rule_off_a_needed_check_is_no_reason_and_a_local_failure_still_is`
  (`test_eps_recommend.py`), `test_with_the_check_rule_off_an_opted_in_directml_runs_and_a_local_failure_stops_it_until_cleared`
  (`test_eps_session.py`), `test_clear_local_failure_removes_the_mark_and_the_count_and_two_more_unclean_exits_mark_the_ep_again`
  (`test_eps_exits.py`) and `test_an_install_while_an_other_ep_runs_in_the_process_is_usable_with_no_restart`
  (`test_eps_store.py`).

## Alternatives rejected

- An environment variable: ER5X rejected it, and a child process of an other application can inherit it.
- A switch that also lets a failed EP run: a failure on this PC is real evidence.
