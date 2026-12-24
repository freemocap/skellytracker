"""The pipelines that an application offers to its user, with each fact and text that it shows.

    list_pipeline_offers()       # in the order of the menu, with one default
    load_offered_pipeline(key)   # the config of `<key>`, also of a file of the user
    refresh_pipeline_offers()    # get the small description files of the experimental pipelines

An application holds no list of pipelines of its own. It saves the key of the choice of its user.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from skellytracker.core.detectors import sources
from skellytracker.core.io.pipeline_observations import (
    ObservationLayout,
    observation_layout,
)
from skellytracker.core.pipelines._runtime.resolve import MISSING_DEPENDENCY
from skellytracker.core.pipelines.catalog import (
    PipelineEntry,
    PipelineNotFoundError,
    PipelineUnavailableError,
    get_pipeline,
    scan_pipelines,
)
from skellytracker.core.pipelines.config import PipelineConfig
from skellytracker.core.pipelines.editing import find_entry, pipeline_problems
from skellytracker.core.pipelines.loading import (
    check_pipeline,
    load_pipeline,
    plan_pipeline_download,
    read_pipeline_file,
)

logger = logging.getLogger(__name__)

_BUILT_IN = {
    "yolox-rtmw-wholebody": "body, hands and face. The best choice for most recordings.",
    "yolox-rtmw-wholebody-high-res": "the same points from a larger image of the person: more accurate, and slower.",
    "mediapipe-holistic-tasks": "body, hands and face with the models of Google. It runs on the CPU.",
    "mediapipe-hands-tasks": "up to two hands. It runs on the CPU.",
}
"""The built-in pipelines in the order of preference, with the text for a menu: the `description` of a file is for its
developers. The first one is the default."""
_ORDER = tuple(_BUILT_IN)
_CHANNELS = ("builtin", "prod", "experimental", "user")
EXPERIMENTAL_SOURCE = "experimental"
REFRESH_AFTER = timedelta(days=1)


@dataclass(frozen=True)
class PipelineOffer:
    """One pipeline for the menu of an application."""

    key: str
    name: str
    description: str
    """What it finds and when to use it, in a few words: a text that can follow the name."""
    version: str
    is_default: bool
    experimental: bool
    made_by_user: bool
    problem: str | None
    """Why the pipeline cannot track, as a sentence for the user. None also when only its model files are absent."""
    needs_download: bool
    needs_execution_provider: bool
    """False for a pipeline that runs only on the CPU."""
    layout: ObservationLayout | None
    """What the pipeline finds. None with a `problem`."""


@dataclass(frozen=True)
class PrecisionText:
    key: str
    label: str
    description: str


_AUTO_PRECISION = PrecisionText("auto", "Auto", "FP16 on a graphics card that supports it well, and FP32 on the CPU.")
_PRECISIONS = {
    "fp16": PrecisionText("fp16", "FP16", "usually faster on a graphics card, with a very small loss of accuracy."),
    "fp32": PrecisionText("fp32", "FP32", "full accuracy, and usually slower on a graphics card."),
}


def precision_texts(precisions: tuple[str, ...]) -> list[PrecisionText]:
    """Auto and each of `PipelineCheck.precisions`, with the texts for a settings screen. The key `auto` stands for no choice."""
    return [_AUTO_PRECISION, *(_PRECISIONS.get(key, PrecisionText(key, key.upper(), "")) for key in precisions)]


def list_pipeline_offers(user_root: Path | str | None = None) -> list[PipelineOffer]:
    """Return the newest version of each pipeline: the built-in ones, the experimental ones, then the files of the user."""
    def place(entry: PipelineEntry) -> tuple[int, int, str]:
        name = entry.key.partition("@")[0]
        return _CHANNELS.index(entry.channel), _ORDER.index(name) if name in _ORDER else len(_ORDER), entry.name.lower() or name

    newest: dict[str, PipelineEntry] = {}
    for entry in scan_pipelines(user_root):
        if not entry.superseded:
            newest.setdefault(entry.key, entry)
    return [_offer(entry, user_root) for entry in sorted(newest.values(), key=place)]


def default_pipeline_key() -> str:
    return f"{_ORDER[0]}@{sources.BUILTIN_SOURCE}"


def _reason(entry: PipelineEntry, error: Exception, user_root: Path | str | None) -> str:
    """Why the pipeline does not load, in one line for a menu. The error of a file has the layout of a log."""
    if entry.channel == "user":
        try:
            if problems := pipeline_problems(read_pipeline_file(entry.path)):
                return problems[0].message
        except (ValueError, OSError):
            pass  # no YAML or no mapping: the error itself says so
    return " ".join(str(error.args[0] if isinstance(error, KeyError) else error).split())


def _offer(entry: PipelineEntry, user_root: Path | str | None) -> PipelineOffer:
    problem, needs_download, needs_ep, layout = None, False, False, None
    try:
        entry = get_pipeline(f"{entry.key}=={entry.version}", user_root)
        config = load_pipeline(entry.path, user_root=user_root)
        needs_ep = check_pipeline(config, user_root=user_root).needs_execution_provider
        layout = pipeline_layout(config, user_root)
        needs_download = bool(plan_pipeline_download(config, user_root=user_root).items)
        missing = [warning.message for warning in entry.warnings if warning.code == MISSING_DEPENDENCY]
        if missing and not needs_download:
            problem = "; ".join(missing)
    except (PipelineUnavailableError, PipelineNotFoundError, ValueError, OSError) as exc:
        problem = _reason(entry, exc, user_root)
    return PipelineOffer(
        entry.key, entry.name or entry.key.partition("@")[0], _menu_text(entry), entry.version, entry.key == default_pipeline_key(),
        entry.channel == "experimental", entry.channel == "user", problem, needs_download, needs_ep, None if problem else layout)


def _menu_text(entry: PipelineEntry) -> str:
    first_paragraph = " ".join(entry.description.strip().partition("\n\n")[0].split())
    return _BUILT_IN.get(entry.key.partition("@")[0], first_paragraph) if entry.channel == "builtin" else first_paragraph


def pipeline_layout(config: PipelineConfig, user_root: Path | str | None = None) -> ObservationLayout:
    """What `config` finds. Raise `ValueError`, with a sentence for the user, when an application cannot track with it."""
    if config.instrumentation.taps:
        raise ValueError("The pipeline has taps, which are only for tests.")
    return observation_layout(check_pipeline(config, user_root=user_root).output_schema)


def load_offered_pipeline(key: str | None = None, user_root: Path | str | None = None) -> PipelineConfig:
    """Load the pipeline of an offer. With None, load the default. Raise as `load_pipeline`, with a sentence for the user."""
    entry = find_entry(key or default_pipeline_key(), scan_pipelines(user_root))
    return load_pipeline(f"{entry.key}=={entry.version}", user_root=user_root)


def refresh_pipeline_offers(user_root: Path | str | None = None, *, wanted: str | None = None) -> str | None:
    """Get the description files of the experimental pipelines. It downloads no model. Return why it did not work, or None.

    It uses the network one time each day, and at once when the pipeline `wanted` is not on this computer.
    """
    if wanted is not None and _present(wanted, user_root):
        return None
    if wanted is not None and wanted.partition("==")[0].endswith((f"@{sources.USER_SOURCE}", f"@{sources.BUILTIN_SOURCE}")):
        return f"The pipeline {wanted} is not on this computer."
    source = next((source for source in sources.list_model_sources(user_root) if source.name == EXPERIMENTAL_SOURCE), None)
    if source is None or (wanted is None and source.fetched_at and datetime.now(UTC) - datetime.fromisoformat(source.fetched_at) < REFRESH_AFTER):
        return None
    from skellytracker.core.detectors.source_refresh import refresh_model_source
    try:
        refresh_model_source(EXPERIMENTAL_SOURCE, user_root)
    except Exception as exc:  # noqa: BLE001 - a computer with no network still tracks, and the user sees why the pipeline is absent
        logger.warning("could not get the experimental pipelines: %s", exc)
        return f"Could not get the experimental pipelines from {sources.HUGGING_FACE} ({exc or type(exc).__name__})."
    return None if wanted is None or _present(wanted, user_root) else f"The pipeline {wanted} is not on this computer, and it is no longer available."


def _present(key: str, user_root: Path | str | None) -> bool:
    try:
        find_entry(key, scan_pipelines(user_root))
    except PipelineNotFoundError:
        return False
    return True


__all__ = [
    "PipelineOffer",
    "PrecisionText",
    "default_pipeline_key",
    "list_pipeline_offers",
    "load_offered_pipeline",
    "pipeline_layout",
    "precision_texts",
    "refresh_pipeline_offers",
]
