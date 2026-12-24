"""The `schema_version` values that this release implements.

A host loads only the versions that it implements. There is no legacy reading of an older version.
skellyspecs gives the versions (`formats.toml`; skellyspecs ADR-YA05). `"2.0.0-alpha.1"` is the current
one, and the package sidecars have it. `"2.0.0"` stays for the sidecars that an exporter wrote before that
rule, for example in the model sources on Hugging Face. A final release removes the pre-release value.
"""
from __future__ import annotations

import re
from typing import Any

from skellytracker.core.model_spec.errors import Failure

IMPLEMENTED_SCHEMA_VERSIONS: tuple[str, ...] = ("2.0.0", "2.0.0-alpha.1")

# SemVer MAJOR.MINOR.PATCH with an optional pre-release tag, and no build metadata.
_IDENTIFIER = r"(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
SEMVER = re.compile(rf"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-{_IDENTIFIER}(?:\.{_IDENTIFIER})*)?")


def check_schema_version(value: Any) -> Failure | None:
    """Return the failure of a `schema_version` value, or None when this release implements it.

    Implements: format.versioning
    """
    if not isinstance(value, str) or not SEMVER.fullmatch(value):
        return Failure(
            "V-format.versioning-1",
            f"schema_version {value!r} is not a SemVer string in quotes, for example \"2.0.0\"",
        )
    if value not in IMPLEMENTED_SCHEMA_VERSIONS:
        return Failure(
            "V-format.versioning-2",
            f"this release does not implement schema_version {value!r}; it implements {list(IMPLEMENTED_SCHEMA_VERSIONS)}",
        )
    return None
