# T0C1 — Model sources: two Hugging Face repositories, sources of the user, and the list from the file-list API

**Status:** absorbed into [`skellytracker/AGENTS.md#layout`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/AGENTS.md#layout), [`core/detectors/sources.py`](../../skellytracker/core/detectors/sources.py), [`core/detectors/source_refresh.py`](../../skellytracker/core/detectors/source_refresh.py), [`core/detectors/model_download.py`](../../skellytracker/core/detectors/model_download.py), [`file-layout.md#selection`](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/model-sidecars/format/file-layout.md#selection), [`tracker-pipelines/file.md#behaviour`](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/tracker-pipelines/file.md#behaviour), 2026-12-08 (user; the absorb pass at 90% of the read path; PR: pending).

This entry changes item 7 of [ADR-S4T7](S4T7-minimal-and-offline-installers.md) and its consequence
"The model manager of MediaPipe gets a hash check". Each other part of that entry stays.

## Decision

1. **Two repositories.** The project has a `prod` repository and an `experimental` repository on
   Hugging Face. `core/model_zoo/model_sources.yaml` names them. The package holds only the sidecars
   and the pipeline files of the built-in pipelines. Each other sidecar, pipeline file and ONNX file
   is in a repository.
2. **Sources of the user.** The user of an application can add sources: a local folder, or a
   Hugging Face repository. A file in the user data folder holds them, and the API adds, removes
   and lists them. The catalog scans a local folder as a sidecar root. No other web address is a
   source.
3. **The list.** The list of a repository comes from the file-list API of Hugging Face, at one
   commit. A repository holds no index file and no hash file. A refresh downloads each new or
   changed sidecar and pipeline file, and checks each file against the blob id of the list. The
   package does not use `huggingface_hub`.
4. **Consent.** A refresh runs only after the user of the application accepts it. The start of an
   application uses no network. A repository with no refresh is "not fetched".
5. **Channel.** Each catalog entry gives its `source` and its `channel`: `builtin`, `prod`,
   `experimental` or `user`. The place of the file gives the channel. A sidecar has no such field.
6. **Order.** For a key with no version, a `builtin` or `prod` entry wins over an `experimental`
   or `user` entry. An `experimental` or `user` entry runs only by its version or by the hash of
   a pipeline node.
7. **Pinned node.** A pipeline node with `sidecar_sha256` uses the sidecar of its `key` that has
   that hash. This is a change of the pipeline spec.
8. **Pipelines.** A source holds pipeline files in the same way. A download of a pipeline also
   gets each sidecar that it pins and the ONNX files of these sidecars.
9. **Pin.** `model_sources.yaml` gives one commit of `prod`. The ONNX files of the built-in
   pipelines download from that commit. The list of each repository reads the head commit. The
   history of `prod` must not be squashed.
10. **Landmark schemas.** For now, a sidecar of a source can use only a landmark schema of the
    package. A sidecar with an other schema is not usable.
11. **MediaPipe.** The model manager of MediaPipe downloads a task file as before, with no hash
    check, no prompt and no row in `model_sources.yaml`. It reads `mediapipe/` of the bundled
    folder `models/` first.

## Reason

- An index file or a hash file is one more file that a person must keep correct for each upload.
  The list of the repository already gives a content hash for each file.
- A channel field in a sidecar is a claim of the file, and a move to `prod` would change the hash
  that a pipeline pins.
- Without item 7, a newer sidecar of a key from a source breaks each built-in pipeline that pins
  the older one.
- Without the pin of item 9, an older release cannot start a built-in pipeline after a file of
  `prod` moves or changes.
- The user wants the task files in the offline installer, not a change of the MediaPipe download.

## Consequences

- The check of a file of the list is the git blob id (SHA-1). SHA-256 applies where a pipeline
  pins a sidecar, and to each ONNX file.
- A first refresh downloads each sidecar of the repository.
- The first use of a MediaPipe task file stays a download with no prompt.

## Alternatives rejected

- **One generated index file for each repository.** It permits any https address and a refresh
  of one file, but each owner must make it before each upload.
- **A hash file beside each sidecar.** More files, and the person who can change a sidecar can
  change its hash file.
- **Each download from the head commit.** No pin to change, but no file of a release can move.

## Open work

The stage [2.6](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/specs/sidecar-implementation-plan.md#26-ep-install-from-one-source-and-the-offline-installers)
of the implementation plan.
