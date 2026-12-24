# H2VD — What an application needs to offer and to save pipelines

**Status:** accepted, 2026-12-24 (user).

## Decision

1. **Offers.** `list_pipeline_offers()` gives an application its whole menu: the newest version of each pipeline, in order, with
   the default, the texts, what the pipeline needs, and the reason when it cannot run. The pipelines of the user come last.
2. **Save.** `save_pipeline()` writes only `<user root>/pipelines/<pipeline_id>.pipeline.yaml`. It runs each check itself, and
   writes a temporary file first, so an error leaves each file as it was. It replaces a file only when the caller gives the hash
   of its present content.
3. **A built-in pipeline never changes.** It opens for an edit as a copy with another `pipeline_id` and the source `user`.
4. **All problems.** `pipeline_problems()` gives each problem of a config with its rule and its node. A load still stops at the
   first one. The checks of the sidecars run last and give one problem.
5. **The facts of the format.** `pipeline_format()`, `list_pipeline_models()` and the model fields of `NodeTypeInfo` give an editor
   the names, outputs, versions and models that it can offer. The pipeline spec does not change.
6. **What a pipeline gives.** `observation_layout()` names the point groups of a pipeline. A pipeline can have no person box, and
   can have no hands or no face. SkellyTracker does not say if that is sufficient for an application.
7. **EP choice.** `core/eps/choice.py` selects the EP for Auto, tests it, falls back, and has the texts for the user. This code
   was in FreeMoCap.
8. **Key without a version.** `get_pipeline(key)` still finds only the built-in and the default sources. The functions of this entry
   also find a pipeline of the user by its key, because its version changes when the user edits it.

## Reason

- An application must not copy these facts, because its copy becomes wrong when a user adds a pipeline or a release adds one.
- Item 2: a hash finds a change by another program, and a file time or a version does not.

## Alternatives rejected

- A folder that the caller chooses: a wrong path could then replace a file outside the pipelines of the user.
- A delete function: nothing needs it yet.
