"""The derived points of a sidecar: the names and the sources that the map `keypoint.derived_points` gives."""
from __future__ import annotations

from typing import Any

PREFIX_TOKEN = "[prefix]"  # noqa: S105 (the marker of a derived point for each prefix)


def expand_derived_points(derived: dict[Any, Any]) -> dict[str, Any]:
    """Return the derived points with each `[prefix]` entry written once for each prefix.

    Implements: post.keypoint.schema

    The key `prefixes` of the map holds the prefix list. The prefix applies to the derived name and
    to each source. An entry without `[prefix]` is literal. Raise `ValueError` for a `[prefix]`
    entry with no prefix list, and for a name that the expansion gives two times.
    """
    prefixes = derived.get("prefixes", [])
    if not (isinstance(prefixes, list) and all(isinstance(item, str) and item for item in prefixes)):
        raise ValueError("prefixes must be a list of strings")
    expanded: dict[str, Any] = {}
    for key, entry in derived.items():
        if key == "prefixes":
            continue
        marked = isinstance(key, str) and key.startswith(PREFIX_TOKEN)
        if marked and not prefixes:
            raise ValueError(f"{key!r} uses [prefix], but the map has no prefixes list")
        for prefix in prefixes if marked else [""]:
            name = prefix + key[len(PREFIX_TOKEN):] if marked else key
            if name in expanded:
                raise ValueError(f"the derived point name {name!r} is not unique")
            if isinstance(entry, str):
                expanded[name] = prefix + entry
            elif isinstance(entry, list):
                expanded[name] = [prefix + item if isinstance(item, str) else item for item in entry]
            elif isinstance(entry, dict):
                expanded[name] = {(prefix + k if isinstance(k, str) else k): v for k, v in entry.items()}
            else:
                expanded[name] = entry
    return expanded
