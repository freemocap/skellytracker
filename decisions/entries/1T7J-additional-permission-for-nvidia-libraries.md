# 1T7J — Additional permission under AGPL section 7 for the NVIDIA libraries

**Status:** absorbed into [`AGENTS.md#8-private-data`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/AGENTS.md#8-private-data), 2026-12-08 (user; the absorb pass at 90% of the read path; PR: pending).

## Decision

1. **The installer.** The `-nvidia-offline` installer of
   [ADR-S4T7](S4T7-minimal-and-offline-installers.md) holds the NVIDIA libraries of the packs
   `cuda` and `trt-rtx` and of the component `gpu-jpeg-cu13`.
2. **The permission.** The project gives an additional permission under section 7 of the GNU
   AGPL version 3 for a combination with these libraries: the NVIDIA CUDA runtime, cuBLAS, cuDNN,
   nvJPEG and TensorRT for RTX. The file
   [`ADDITIONAL-PERMISSION.md`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/ADDITIONAL-PERMISSION.md) beside `LICENSE` holds the text
   that the user approved. `README.md` names the file.
3. **freemocap.** freemocap adds the same text in its own repository before its first
   `-nvidia-offline` installer.
4. **Notice.** The installer holds a notice and the licence texts of NVIDIA.
5. **The grant.** The user said on 2026-12-07 that the user can grant the permission for
   skellytracker and for freemocap.
6. **No scan.** The user accepts the licences of the dependencies. Do not scan the repositories
   or their dependencies for third-party GPL or AGPL code.

## Reason

This is a reading of the licence texts. It is not legal advice.

- The licence of each of the three NVIDIA products lets an application hold its runtime files
  [@nvidiaCudaEula; @nvidiaCudnnLicense; @nvidiaTensorrtRtxLicense].
- Each of the three licences forbids a use that makes the product subject to an open source
  licence. The texts of CUDA and of cuDNN say: "You may not use the SDK in any manner that would
  cause it to become subject to an open source software license"
  [@nvidiaCudaEula; @nvidiaCudnnLicense]. The text of TensorRT for RTX has the same rule for "the
  Software or Derivatives" [@nvidiaTensorrtRtxLicense].
- skellytracker and freemocap have the AGPL licence. AGPL asks for the source of each part of
  one work. An additional permission removes that demand for the named libraries.
- A download at run time comes from the index of the vendor. The project does not distribute
  those files, so the permission is necessary only for the installer.

## Consequences

- A library that the text does not name has no permission. A new NVIDIA library in a pack needs
  a change of the text, and a new entry.

## Alternatives rejected

- **No NVIDIA library in an installer.** A system with an NVIDIA GPU and no network then has no
  GPU EP.
