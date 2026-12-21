# 7F3E — An older Python only in the export environment of an exporter; judge an ONNX file by its content

**Status:** accepted, 2026-12-02 (user).

This entry changes items 1 and 2 of [ADR-0GHT](0GHT-python-3-13-in-each-environment.md) for one
case. Each other part of that entry stays.

## Decision

1. **The exception.** The export environment of an upstream library can be an isolated container
   with an older Python. An example is the Docker stack of OpenMMLab-Exporter: Python 3.8, torch
   2.0.0 and mmdeploy 1.3.1. The exception is only for an exporter.
2. **What stays Python 3.13.** The environment of the exporter on the host, this repository, the
   kit tools and the spec repository run Python 3.13. The exporter still uses the skellytracker
   package as its ONNX host.
3. **No assumption from the export stack.** Do not derive the opset, the IR version or the graph
   form of an ONNX file from the versions of its export environment. An exporter can change an ONNX
   file after the export, for example to a current opset. Judge each file by its content: the
   checks of the acceptance gate read the file.

## Reason

- The user ruled it on 2026-12-02. The OpenMMLab modules had no update for years, so they stay
  isolated in their old stack.
- The user said that the exception applies to each later exporter, and only to exporters.
- A session assumed an old opset from torch 2.0.0. The user corrected it: an exporter can update
  its ONNX files after the export.

## Consequences

- The upstream reference values of a `parity/` folder can come from the container. The raw values
  come from the package on the host.
- The repository `skellyspecs` states the 3.13 rule in its exporter guide as a hard limit. Its
  session changes that text after the first pass of the rebuild of OpenMMLab-Exporter.
