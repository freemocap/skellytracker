# MH5F — A per-process cache of the sidecar scan

**Status:** absorbed into [`skellytracker/AGENTS.md#layout`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/AGENTS.md#layout), 2026-12-14 (user; PR: pending).

## Decision

1. `scan_sidecar_roots()` of `core/detectors/catalog.py` keeps its result in a cache of the process.
2. The key of the cache holds the user root, the package root, the reason of `_missing_extra("onnx")`,
   and for each root its source, its channel and the path, the modification time in ns and the size of
   each `.yaml` file. A new, changed or removed file of a root thus gives a new scan. No event must
   clear the cache. A model download does not change the result: the scan reads only sidecar files,
   and the catalog finds the ONNX files after the scan.
3. The cache holds the scans of the last 8 keys.
4. A caller must not change an item of the returned list. The cache shares the items.

## Reason

freemocap asked for it. Its fast tests call `load_pipeline` 316 times in one process, for 125 s or
24 % of its suite, with 2 to 4 keys. Each load scanned and parsed each sidecar again.

## Consequences

- A `$ref` fragment outside the scanned roots does not change the key. A change of such a fragment
  shows after a change of a file of a root, or in a new process. The package fragments do not change
  at run time.
- A test that patches an input of the scan other than these (for example `sections.IMPLEMENTED_SECTIONS`)
  must use its own root, so that its key is new. The tests of the catalog do this today.
- freemocap can keep its own schema cache with no clear event from skellytracker.

## Evidence

On the development system (Windows 11), with the libyaml parser of ADR-PX16, one run each:
`load_pipeline("yolox-rtmw-wholebody@skellytracker")` took 0.124 s warm before this entry and 0.032 s
after it, the mean of 20 calls. The scan was about 78 % of a profiled load. The non-video tests with
`-n 4` took 99 s before and 87 s after. The freemocap numbers are those of the freemocap session
(freemocap 54c044aa with skellytracker f35e4e29, Windows, one run).
