# QV2Y — `probe_host()` names the driver stack of each GPU

**Status:** absorbed into [`records.py`](../../skellytracker/core/system/records.py), [`skellytracker/AGENTS.md#layout`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/AGENTS.md#layout), 2026-12-14 (user; PR: pending).

## Decision

1. `GpuInfo` has the field `driver_stack`: `nvidia`, `wddm`, `rocm`, `apple` or `None`. It names the
   stack whose version is in `driver_version`.
2. `with_driver_stack()` of `skellytracker/core/system/host.py` sets it after the merge of the NVML
   GPUs and the OS GPUs:

| GPU | `driver_stack` | `driver_version` |
|---|---|---|
| NVIDIA, on each OS | `nvidia` | The NVIDIA version. A four-part DXGI version gets the NVIDIA form: `32.0.16.1088` becomes `610.88`. |
| Each other GPU on Windows | `wddm` | The four-part Windows version |
| AMD on a Linux host with ROCm | `rocm` | The ROCm release, for example `10.2.0` |
| Each GPU on macOS | `apple` | The macOS version |
| Each other GPU on Linux | `None` | The version of the kernel module, or `None`, as before |

3. A version that does not have the form of its stack gives `driver_stack` `None`. The version stays.
4. `rocm_version()` gives `major.minor.patch` when the file holds the patch number. It gave
   `major.minor`.

## Reason

The certify report format 1.13.0 of `skellyspecs` (section 3.3, "Driver of a GPU") has the field
`driver_stack`. A reader can then compare two versions of one stack only. The four-part DXGI version
gave a wrong NVIDIA driver branch (`driver_branch()` of `core/eps/catalog.py` took R30 from
`32.0.16.1088`) when NVML did not load.

## Consequences

- The key of a stored pack verification (`verdict_key()` of `core/eps/store.py`) and the folder of
  the compile cache hold `driver_version`. On a Mac and on an AMD system with ROCm, they change one
  time. The next use of the pack verifies it again.
- On an AMD system with ROCm, a new `amdgpu` kernel module with the same ROCm release and the same
  kernel release does not give a new key.
- The words `mesa` and `intel-compute` of the format are not used: no reader of this package reads
  these two versions.

## Evidence

On the development system (Windows 11), `probe_host()` gives `wddm` `32.0.101.7088` for the Intel
GPU and `nvidia` `610.88` for the NVIDIA GPU. The DXGI reader with no NVML also gives `610.88`. The
rows for macOS and ROCm ran on fakes only. They are not verified until a certify report gives them.
