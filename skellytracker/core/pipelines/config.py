"""The model of the pipeline config: ``PipelineConfig``, the node configs and the node types.

Implements: pipeline.file
Implements: pipeline.graph

These modules have the code of ``tracker-pipelines/reference/pipeline_config.py`` of the specs
repository. The JSON Schema of the model must agree with the committed ``tracker-pipelines/pipeline.schema.json``
(ADR-3SF2 item 3): ``tests/pipelines/test_builtins.py`` compares the package copy with the model.

The code is in four modules: ``params.py`` (the params models), ``node_types.py`` (the node types and their config
models), ``structure.py`` (the structural load checks) and this module, with ``PipelineConfig``, the model of one
pipeline file.

The load checks that need a sidecar or an installed model (hashes, roles, decode params, point
names, geometries, instance sources, ``max_instances`` limits) are not in these modules.
``_runtime/resolve.py`` does them at load.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from skellytracker.core.pipelines.node_types import (
    NodeConfig,
)
from skellytracker.core.pipelines.params import (
    NAME,
    OUTPUT_TYPES,
    SEMVER,
    SOURCE_NAME,
    Strict,
)
from skellytracker.core.pipelines.structure import check_structure


class Tap(Strict):
    action: Literal["record", "replay"] = Field(description="`record` writes the port; `replay` reads it from files.")
    port: str = Field(description="`<node>.<port>`, with no `@prev`.")
    name: str = Field(description="The name of the tap and of its sub-folder.", pattern=NAME)


class Instrumentation(Strict):
    timing_spans: list[str] = Field(
        default_factory=list, description="`<node>.<span>`, `pipeline.run`, `frame.decode` or `frame.upload`. Empty: no timing span is on."
    )
    taps: list[Tap] = Field(default_factory=list, description="The record and replay taps.")


class Source(Strict):
    name: str = Field(
        description="Who made the file, for example `skellytracker`. The key is `<pipeline_id>@<name>`.", pattern=SOURCE_NAME
    )
    version: str = Field(description="The version of the file. Without a version pin, the newest version of a key in the channels builtin and prod wins, in PEP 440 order.", min_length=1)


class PipelineConfig(Strict):
    """One pipeline file: `<pipeline_id>.pipeline.yaml`."""

    schema_version: str = Field(description="The pipeline spec version, in SemVer, in quotes.", pattern=SEMVER)
    pipeline_id: str = Field(description="The id of the pipeline. The file name is `<pipeline_id>.pipeline.yaml`.", pattern=NAME)
    name: str = Field("", description="The name of the pipeline for people, on one line. A host shows `pipeline_id` when it is empty.", pattern=r"^[^\r\n]*$")
    source: Source = Field(description="The source of the file, as the sidecar `source`: `{name, version}`.")
    description: str = Field("", description="Text for people about the pipeline. It can have more than one line.")
    nodes: list[NodeConfig] = Field(description="The nodes, in any order.", min_length=1)
    outputs: dict[str, str] = Field(
        description="The delivered outputs: `wholebody`, `holistic`, `hands` or `boxes` to `<node>.<port>`, with no `@prev`. One key or more.",
        min_length=1,
        json_schema_extra={
            "properties": {key: {"type": "string", "description": f"A `{kind}` port."} for key, kind in OUTPUT_TYPES.items()},
            "additionalProperties": False,
        },
    )
    instrumentation: Instrumentation = Field(default_factory=Instrumentation, description="Timing spans and taps.")

    @model_validator(mode="after")
    def _structure(self) -> PipelineConfig:
        check_structure(self)
        return self


def written_form(config: PipelineConfig) -> dict[str, Any]:
    """Return the plain mapping of `config` with only the keys that it gives.

    The mapping loads again. A dump with each default does not (ADR-97X9 item 10). A value that the
    caller changed after the load is a value that the config gives.
    """
    # pydantic does not mark a change inside a default value, for example in the default `params`
    # of a node. The second dump holds each value that is not the default.
    return _union(config.model_dump(mode="json", exclude_unset=True), config.model_dump(mode="json", exclude_defaults=True))


def _union(written: Any, changed: Any) -> Any:
    """Return `written` with each key that only `changed` has, at each level."""
    if isinstance(written, dict) and isinstance(changed, dict):
        return {**changed, **{key: _union(value, changed[key]) if key in changed else value for key, value in written.items()}}
    if isinstance(written, list) and isinstance(changed, list) and len(written) == len(changed):
        return [_union(*pair) for pair in zip(written, changed, strict=True)]
    return written
