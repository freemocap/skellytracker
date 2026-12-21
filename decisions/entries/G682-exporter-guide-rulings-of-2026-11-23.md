# G682 — The exporter guide of 2026-11-23: its parts, the path source, the test run and the Python 3.13 route

**Status:** accepted, 2026-11-23 (user).

## Decision

1. **Scope.** The draft exporter guide has the parts for the bootstrap of an exporter repository
   and for the export work up to the hand-over and the acceptance gate. Benchmarking is not in the
   guide yet. Each new part is in a folder beside `sidecars/`
   ([ADR-x64y](x64y-draft-exporter-guide-folder.md) item 4).
2. **Rebuild.** A rebuild of an exporter starts on a new empty branch, with a new decision log
   from the bootstrap kit. Its agent does not read the old exporter code. No code is shared
   between the exporters for now.
3. **Path source.** Until the 2.0.0 pre-release is published, an exporter takes skellytracker from
   the local checkout as a path source. Then it pins that release. This replaces the rule "do not
   add skellytracker as a dependency of your repo yet" of the batch conversion check.
4. **Test run.** The first test of the guide is the re-export of `yolox-person` and
   `rtmw-wholebody133` by a rebuilt OpenMMLab-Exporter, with their reference files
   ([ADR-T41E](T41E-reference-files-of-a-model-bundle.md)). It ends at the hand-over and the
   acceptance gate. A passed test run moves the guide out of the draft folder, to
   `exporter-guide/` of the repository `skellyspecs`
   ([ADR-2DJ8](2DJ8-spec-tools-with-no-package-import.md) item 1). This replaces the target
   `specs/exporter-guide/` of [ADR-x64y](x64y-draft-exporter-guide-folder.md).
5. **Route for the OpenMMLab conversion.** The conversion runs on Python 3.13
   ([ADR-0GHT](0GHT-python-3-13-in-each-environment.md)): the upstream `mmpose` and `mmdet`, with
   no `mmdeploy`, and `mmcv` built from source. If that build fails, the fallback is `mmcv-lite`
   with a stand-in for the compiled `mmcv.ops`. A container with an older Python is not allowed.
   The test run starts with a small trial on the CPU that proves the route.
6. **Other repositories.** This repository changes no exporter repository. The exporter session
   runs the trial and the rebuild.

## Reason

- The user wants to rebuild OpenMMLab-Exporter from the guide and to prove the guide on a real
  export.
- Item 5: the old conversion ran in a container with Python 3.8.10. A study of the package
  sources found no release of the OpenMMLab stack that needs an older Python by its metadata. It
  ran nothing: the trial is the first measurement.

## Evidence

- The study read the package index and the source repositories at fixed tags on 2026-11-23. Its
  facts are in the guide page `libraries/openmmlab-test-run.md`, each marked "reported, not
  verified".

## Open work

[open-work.md](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/open-work.md)
