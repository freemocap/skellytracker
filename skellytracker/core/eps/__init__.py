"""Execution providers: the EP catalog, the EP store, the session build and the recommendation.

A plain `import skellytracker.core.eps` loads no `onnxruntime`. No environment variable selects
the EP or the device: the caller passes a concrete EP key as `execution_provider`.

An application, for example freemocap, holds no fact about an EP. It shows the EPs from `status()`
and takes its recommended and automatic choices from `recommend()`:

- `EpStatus.eps` has one `PackStatus` for each EP key of this platform, in the order of the EP
  catalog: `trt-rtx`, `cuda`, `coreml`, `amdgpu`, `migraphx`, `directml`, `cpu`. The order is a
  contract. A platform shows only its own EPs.
- A `field-test` EP (`PackStatus.catalog_status`, today `amdgpu` and `migraphx`) is
  usable only after an explicit opt-in: `skellytracker-eps install KEY --field-test` or `opt_in_field_test(key)`. Without the opt-in its `state` is `field_test`. `recommend()` never gives it (ADR-Z5X7).
  An application records the explicit choice of the user with `opt_in_field_test(key)`. For a pack or a Windows ML
  EP, after the confirmation of the user, it calls `opt_in_field_test(key)` and then
  `install(plan_install([key], field_test=True))`, as the CLI does (ADR-8S4F).
- `directml` needs no opt-in, and `recommend()` never gives it (ADR-W3DM).
- `migraphx` is a pack for ROCm 10.2 on Linux only (ADR-X08T). `amdgpu` is an EP of the Windows ML catalog on Windows only. Windows installs
  the package of a Windows ML EP: `PackStatus.source` is `windows-ml` (ADR-XSE7).
- `install(plan_install([key]), progress=..., cancel=...)` is the one install call for a pack EP
  and for a Windows ML EP (`InstallPlan.windows_ml_keys`). For a Windows ML EP, `InstallProgress`
  has `fraction` from Windows ML and no bytes, and a cancel asks Windows ML to stop the install.
  `remove(execution_provider=key)` removes the Windows ML package of the key only when this EP
  store installed it, and never a package that was on the PC before. It returns `RemoveResult`.
- `PackStatus.usable` is true when a run can use the EP now. An application does not compare
  `PackStatus.state` with a list of states.
- `PackStatus.install_hint` is the text with the command that installs or repairs the pack, or None.
- `PackStatus.uses_gpu` is true when the EP runs a model on a GPU.
- `PackStatus.description` is one sentence for a user, from `description` of the EP catalog.
- `PackStatus.devices` holds the GPUs of this host that the EP can use, as `RunDevice` records, in
  the order of `run_devices(key)`. `status()` still loads no library and uses no network.
- `PackStatus.checks` holds one `DeviceCheck` for each GPU that passes the floors of the EP:
  `certified`, `local_result` and `usable`. An application offers an EP on a GPU from `checks[n].usable`.
- The check rule (`gate.py`, ADR-ER5X): `check_start()` and `build_session()` raise `EpUnavailableError` for an EP that
  failed on the GPU on this PC, for example after two unclean exits in a row or a failed trial run. `PackStatus.usable`,
  `PackStatus.devices` and `recommend()` obey the rule. `clear_local_failure(key, device_key)` removes the failure
  when the user chooses the EP again (ADR-8S4F).
- `verify([key])` repeats the trial run in a child process. `Verdict.ok` true ends the stop after a failed trial run.
  `PackStatus.failed_trial` and `failed_trial_detail` give that failure, also after the user allowed the EP (ADR-V7NW).
  `end_local_permission(key, device_key)` takes that permission back. It also ends when the driver changes.
- `note_exit_requested()` is the exit notice: an application calls it when the user closes it, so that the end of
  its process does not count as an unclean exit.
- `suggest_execution_provider(saved_execution_provider)` gives the EP key to use on this host for an
  EP key that a setting of an older release holds, or None. The key is an EP that this host
  supports. It can need an install first: `PackStatus.usable` and `PackStatus.install_hint` of the
  key tell the application. An application calls it only for such a setting. On None, the
  application uses the recommendation.
- `choose_execution_provider(key or None)` gives the EP of a run with the sentences for the user, and tests an EP before its
  first use. `execution_provider_settings()` gives each EP with its texts for a settings screen, and `install_job(key)`,
  `check_again_job(key)` and `allow_execution_provider(key)` are the commands of that screen.
- `PackStatus.certified` is true when the project has a reviewed pass of the EP on this GPU model
  on this OS.
"""

from skellytracker.core.eps.catalog import EpCatalog, load_catalog
from skellytracker.core.eps.choice import (
    EpChoice,
    EpJob,
    EpJobResult,
    EpSetting,
    EpSettings,
    EpStoppedError,
    allow_execution_provider,
    check_again_job,
    choose_execution_provider,
    execution_provider_settings,
    install_job,
)
from skellytracker.core.eps.exits import (
    clear_local_failure,
    end_local_permission,
    note_exit_requested,
)
from skellytracker.core.eps.gate import set_check_rule
from skellytracker.core.eps.installer import download, gc, install, plan_install, remove
from skellytracker.core.eps.recommendation import (
    recommend,
    run_devices,
    select_precision,
)
from skellytracker.core.eps.records import (
    DeviceCheck,
    EpCandidate,
    EpRecommendation,
    EpStatus,
    GcResult,
    InstallOffer,
    InstallPlan,
    InstallProgress,
    InstallResult,
    ModelRef,
    PackStatus,
    PlannedPack,
    RecommendationSource,
    RegisteredEp,
    RemoveResult,
    RunDevice,
    SelftestResult,
    SessionReport,
    Verdict,
    WheelRef,
)
from skellytracker.core.eps.registration import ensure_registered
from skellytracker.core.eps.self_test import selftest
from skellytracker.core.eps.session import build_session
from skellytracker.core.eps.state import check_start, status, suggest_execution_provider
from skellytracker.core.eps.store import (
    opt_in_field_test,
    store_root,
    use_bundled_resources,
)
from skellytracker.core.eps.verification import verify

__all__ = [
    "DeviceCheck",
    "EpCandidate",
    "EpCatalog",
    "EpChoice",
    "EpJob",
    "EpJobResult",
    "EpRecommendation",
    "EpSetting",
    "EpSettings",
    "EpStatus",
    "EpStoppedError",
    "GcResult",
    "InstallOffer",
    "InstallPlan",
    "InstallProgress",
    "InstallResult",
    "ModelRef",
    "PackStatus",
    "PlannedPack",
    "RecommendationSource",
    "RegisteredEp",
    "RemoveResult",
    "RunDevice",
    "SelftestResult",
    "SessionReport",
    "Verdict",
    "WheelRef",
    "allow_execution_provider",
    "build_session",
    "check_again_job",
    "check_start",
    "choose_execution_provider",
    "clear_local_failure",
    "download",
    "end_local_permission",
    "ensure_registered",
    "execution_provider_settings",
    "gc",
    "install",
    "install_job",
    "load_catalog",
    "note_exit_requested",
    "opt_in_field_test",
    "plan_install",
    "recommend",
    "remove",
    "run_devices",
    "select_precision",
    "selftest",
    "set_check_rule",
    "status",
    "store_root",
    "suggest_execution_provider",
    "use_bundled_resources",
    "verify",
]
