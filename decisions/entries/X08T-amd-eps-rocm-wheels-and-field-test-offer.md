# X08T — AMD EPs: ROCm from wheels in the `migraphx` pack; field-test EPs in the download prompt

**Status:** accepted, 2026-12-07 (user).

This entry changes [ADR-6A1Y](6A1Y-field-test-and-amd-eps-consolidation.md): items 2 and 7 of its
part XSE7, and the rule "never recommended" of its part Z5X7 for the prompt only. Each other part
of that entry stays.

## Decision

1. **One ROCm release.** `migraphx` has one pack, for ROCm 10.2. The packs for ROCm 10.0 and 10.1
   go.
2. **ROCm in the pack.** The pack holds the EP wheel, `migraphx-libs` and the ROCm wheels of AMD:
   `rocm-sdk-core`, `rocm-sdk-libraries` and the device wheel of the GPU. `install()` selects the
   device wheel from the architecture of the GPU. The package does not read a ROCm release of the
   host, and the host needs only the kernel driver.
3. **Supported architectures.** A GPU architecture that the support list of AMD for the ROCm
   release does not hold gets no device wheel, in a pack and in an installer. On such a GPU,
   `migraphx` is `unsupported`.
4. **Windows.** The catalog EP `migraphx` of Windows ML goes. `amdgpu` is the only EP from the
   Windows ML catalog. `directml` is the way for an AMD GPU with no network. The hardware class
   `amd-windows` lists `amdgpu`, `directml` and `cpu`.
5. **Order.** AMD on Linux is first a download at run time only. The `-amd-offline` installer of
   [ADR-S4T7](S4T7-minimal-and-offline-installers.md) waits for these:
   - Its pack holds each supported device wheel. The build removes
     `librocprof-trace-decoder.so` and the files of ROCgdb from the unpacked pack.
   - A certify report from a Linux system with an AMD GPU passes on such a pack.
   - The installer holds a notice file with the licence texts of the ROCm wheels.
6. **Field-test EPs in the prompt.** The download prompt of ADR-S4T7 also offers a field-test EP,
   with the text that the EP is experimental: `amdgpu` for an AMD GPU on Windows, `migraphx` for
   an AMD GPU on Linux, and `directml` for an Intel GPU on Windows. `directml` is also the offer
   for an AMD GPU on Windows when `amdgpu` is not possible. `directml` needs no download, so its
   offer is only the quick check. An accepted offer is the opt-in of the field test. Only a pass
   of the quick check makes the EP usable. The automatic choice of `recommend()` stays as it is:
   it never gives a field-test EP. The result of `recommend()` gets one more value, for the
   field-test EP of the GPU.
7. **Watch for the Windows wheel of AMD.** A scheduled workflow runs `tools/check_amd_wheel.py`
   one time each week, with the code of `development`. The tool reads the PyPI record of
   `onnxruntime-ep-amdgpu` and the wheel index of AMD. It opens one issue in the upstream
   repository when a release with a `win_amd64` wheel exists. An AMD pack and an offline
   installer for Windows are then possible.
8. **DirectML version.** The certify report records the path and the version of the
   `DirectML.dll` that the process loaded. The PyInstaller test asserts that the bundle holds
   `DirectML.dll`.

## Reason

- The libraries of the wheels of AMD search the folders of the ROCm wheels beside them in one
  folder [@amdRocmWheelIndex]. A pack folder has that layout. Thus the user installs no ROCm, and one release needs no check of the host.
- The licence of the trace decoder says that a person may not "distribute, publish, display,
  sublicense, assign or otherwise transfer the Software" [@amdRocprofTraceDecoderLicense]. The
  project must not hold that file in an installer. A download at run time comes from the index
  of AMD.
- No session of this project ran an AMD EP on AMD hardware. The first report must come from a
  download at run time.
- Without the offer of item 6, a user with an AMD GPU or an Intel GPU gets no prompt, and no
  report comes.

## Consequences

- `ROCM_VERSION_FILE` of `core/system/host.py` and the reasons `rocm-missing` and `rocm-version`
  go.
- Each fact of Linux and of AMD hardware stays "not verified" until a certify report gives it:
  that the libraries of the pack load, that a device wheel is necessary, and that a session runs
  without the two removed parts.
- The licence texts of the ROCm wheels are read only in part. Read each text before the
  `-amd-offline` installer is published.

## Alternatives rejected

- **ROCm on the host.** The user must install ROCm of the correct release, and the package must
  find and load it.
- **A written permission of AMD for the trace decoder.** It has no date.

## Open work

The stage [2.6](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/specs/sidecar-implementation-plan.md#26-ep-install-from-one-source-and-the-offline-installers)
of the implementation plan.
