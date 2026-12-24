"""Recoverable error types for sidecar parsing, composition, and validation.

Every error names the offending file (and directive, where applicable) so a
caller can present an actionable message pointing at the exact YAML that
caused the failure.
"""

from __future__ import annotations

from skellytracker.core.model_spec.errors import (
    SidecarError,
    SidecarParseError,
    SidecarRefError,
    SidecarSchemaVersionError,
)


class SidecarBaseError(SidecarError):
    """A `base` directive is invalid: missing target or a path that escapes
    `{cache_dir}`."""


class SidecarValidationError(SidecarError):
    """A resolved sidecar document failed Pydantic model validation.

    Wraps the underlying `pydantic.ValidationError` in `__cause__`.
    """


__all__ = [
    "SidecarBaseError",
    "SidecarError",
    "SidecarParseError",
    "SidecarRefError",
    "SidecarSchemaVersionError",
    "SidecarValidationError",
]
