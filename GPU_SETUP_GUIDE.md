# GPU setup

The base dependency `onnxruntime` gives the CPU EP, the CoreML EP on macOS and the DirectML EP on
Windows. The DirectML EP is in a field test (see [Field test](#field-test)). A GPU EP for an
NVIDIA GPU comes as a plugin EP pack. The command `skellytracker-eps install` puts a pack in the EP
store of the user. A pack is not a dependency of the package
([ADR-N6E8](decisions/entries/N6E8-onnxruntime-1-30-on-each-os.md) items 2 and 3). The AMD GPU EPs
are in a field test too: a pack on Linux, and a package of the Windows ML catalog on Windows
([ADR-XSE7](decisions/entries/XSE7-amd-eps-in-the-field-test.md)).

The pipelines (`skellytracker.core.pipelines`) can use each EP of the table. The older `Tracker` takes `cpu`,
`cuda`, `coreml` and `directml`. Its `cuda` uses the `cuda` pack. When it selects the EP itself and takes `cpu` on a
system with an NVIDIA GPU, it logs one warning with the reason and the command that helps.

## EP keys

| Key | EP | Needs |
|---|---|---|
| `trt-rtx` | NVIDIA TensorRT for RTX, pack `onnxruntime-ep-nv-tensorrt-rtx-cu13` | An NVIDIA GPU with compute capability 8.0 or higher, and a driver of R580 or later on Windows, or R590 or later on Linux |
| `cuda` | NVIDIA CUDA, pack `onnxruntime-ep-cuda13` with cuBLAS and cuDNN | An NVIDIA GPU of the Turing generation or newer (compute capability 7.5), and a driver of R580 or later |
| `coreml` | Apple Core ML, a part of ONNX Runtime | macOS on Apple Silicon |
| `amdgpu` | AMD GPU EP of the Windows ML catalog | Windows, an AMD GPU, an AMD driver 24.12.1 or later, and the field-test opt-in |
| `migraphx` | AMD MIGraphX. Linux only: pack `onnxruntime-ep-migraphx` for ROCm 10.2, with `migraphx-libs` | An AMD GPU and the field-test opt-in. ROCm 10.2 is installed |
| `directml` | Microsoft DirectML, a part of the Windows ML build of ONNX Runtime | Windows and a DirectX 12 GPU, and the field-test opt-in |
| `cpu` | The CPU EP, a part of ONNX Runtime | – |

- The packs use CUDA 13. R580 is the first driver branch with CUDA 13.
- An NVIDIA GPU older than Turing runs on the CPU only. No driver gives it CUDA 13.
- Classic TensorRT (`trt`) is not available: its last ONNX Runtime release needs CUDA 12. Use `trt-rtx`.
  OpenVINO, QNN and Vitis AI are reserved keys. A request for one fails with the reason.
- The `migraphx` pack holds ROCm 10.2: the system needs only the kernel driver of the GPU, and no
  ROCm install. The install takes the ROCm device files of the GPU architecture. For a GPU with no
  such files in the pack, the state is `unsupported` with the reason code `gfx-target-unsupported`,
  or `gfx-target-unknown` when the kernel driver does not give the architecture. This is not
  verified on an AMD system. AMD tested the pack with ONNX Runtime 1.29 only, so its state is
  `untested-ort`.
- You do not need a CUDA toolkit. The packs hold their libraries.

## Install a pack

```sh
uv run skellytracker-eps status              # the EP state of this host; no network
uv run skellytracker-eps install --dry-run   # the plan and its size
uv run skellytracker-eps install             # each pack that a GPU of this host can run
uv run skellytracker-eps install cuda        # one pack
```

- A download starts only after this command. skellytracker never downloads a pack in the background.
- `install` shows the download size and a licence link for each pack. Then it asks one question.
  `--yes` answers it. With no terminal and no `--yes`, the command stops with exit code 2.
- The `trt-rtx` pack is about 106 MB. The `cuda` pack is about 966 MB.
- After the install, a child process registers the pack and runs a trial session on a small model.
- A plain `uv sync` gives the CPU core. It does not change the EP store.

## Field test

An EP in a field test has had little testing on that OS. Today these are
`directml` on Windows ([ADR-Z5X7](decisions/entries/Z5X7-field-test-state-and-directml.md)),
`amdgpu` on Windows and `migraphx` on Linux ([ADR-XSE7](decisions/entries/XSE7-amd-eps-in-the-field-test.md)).

```sh
uv run skellytracker-eps install directml --field-test   # the opt-in; DirectML needs no download
uv run skellytracker-eps install migraphx --field-test   # Linux: the pack
uv run skellytracker-eps install amdgpu --field-test     # Windows: the Windows ML package
```

- The EP store keeps the opt-in. Without it, a request for the EP fails with exit code 3 and the
  state `field_test`. No other EP runs in its place.
- `status()` shows the EP with the state `field_test` and the `catalog_status` `field-test`.
  `recommend()` never gives the EP, also after the opt-in.
- The app offers DirectML for AMD GPUs only. You can opt in on each GPU, for example to test it.
- For `amdgpu`, `install` asks one question. Then Windows downloads and installs the package of
  the Windows ML catalog. `skellytracker-eps remove amdgpu` removes that package only when this
  install added it. It never removes a package that was on the system before.

## The EP store

The store is the folder `eps` in the user data folder of skellytracker, for example
`%LOCALAPPDATA%\skellytracker\eps` on Windows and `~/.local/share/skellytracker/eps` on Linux.
`SKELLYTRACKER_EP_STORE` sets a different folder for the whole process. Each checkout and each
application of the user share one store.

- On Windows, a file path of a pack must have fewer than 240 characters. If `install` refuses the
  store path, set `SKELLYTRACKER_EP_STORE` to a shorter folder.
- `skellytracker-eps gc` deletes the packs that no environment needs.
- `skellytracker-eps remove <pack_id>` deletes one pack. On Windows, first close each application that
  uses the pack: the command fails while a file of the pack is open.
- `skellytracker-eps install` replaces a pack that has a missing or changed file.

## An EP that fails on this system

`skellytracker-eps install` checks a new pack: it runs a small model on the GPU and compares the results with the CPU.
skellytracker stops an EP on a GPU model of this system when:

- the check gives wrong results, crashes, does not end or gives an error;
- the EP ended the application two times in a row.

A pipeline then does not use the EP. The older `Tracker` obeys only the second rule. The EP stays stopped after a driver update. `skellytracker-eps status` shows the reason. To
check it again, for example after a driver update:

```sh
uv run skellytracker-eps verify cuda
```

A check that passes ends the stop after a failed check. To use the EP with no new check:

```sh
uv run skellytracker-eps retry cuda
```

After a failed check, each run then gives a warning, because the results can be wrong. After a driver update, the EP is
stopped again.

## Install with no network

```sh
uv run skellytracker-eps download cuda --platform win_amd64 --dest wheels   # on a host with a network
uv run skellytracker-eps install cuda --from-dir wheels                     # on the target host
```

Use this procedure when a proxy or a firewall blocks the download. The platform tags are
`win_amd64` and `manylinux_x86_64`. The sha256 of each wheel must agree with the EP catalog.

The download uses the system proxy setting and the system trust store. A PAC file is not supported.
`SSL_CERT_FILE` or `SSL_CERT_DIR` sets a different trust store. `skellytracker-eps doctor` shows the
proxy, the trust store and if each index is reachable.

## Select an EP

No environment variable selects the EP or the device. The caller passes a concrete key.

`import skellytracker` sets `ORT_DISABLE_TELEMETRY=1` when the variable is not set. This switches
off the telemetry client that some ONNX Runtime builds contain. A value that you set stays. An
application that imports `onnxruntime` before skellytracker must set the variable itself, before
that import
([ADR-BZ7X](decisions/entries/BZ7X-onnx-runtime-telemetry-switch-and-scan.md)).

```python
from skellytracker.core import eps

choice = eps.recommend("performance")        # or "accuracy", which is `cpu` with fp32
session, report = eps.build_session(
    "model.onnx",
    execution_provider=choice.chosen.ep_key,
    ep_options=dict(choice.options),
)
print(report.used_ep, report.cpu_nodes, report.cpu_op_types)
```

- `recommend()` reads a table of hardware classes. It runs no benchmark. `choice.skipped` names each
  faster EP that is not ready, with the reason.
- `build_session()` never runs a session on an other EP than the requested EP. It raises
  `EpUnavailableError` with the install command when the pack is not ready.
- A node of a model can run on the CPU EP. `report.cpu_nodes` and `report.cpu_op_types` report it.
- With no `device_key`, a session uses the GPU with the most VRAM. `eps.run_devices("cuda")` lists
  the GPUs with their device keys. `directml` can use each GPU of the host.
- The session takes the ONNX Runtime device of the GPU of `device_key`: the PCI ids, then the LUID
  on Windows. For DirectML, the ONNX Runtime option `device_id` is the DXGI adapter index. On a host
  with two GPUs, that index can name the other GPU.

## EP options

`ep_options` maps option names to string values. Each other option is refused.

| EP | Allowed options |
|---|---|
| `cuda` | `prefer_nhwc` (`0`, `1`), `use_tf32` (`0`, `1`), `arena.max_mem` (positive bytes) |
| `trt-rtx` | `enable_cuda_graph` (`0`, `1`) |
| `coreml` | `MLComputeUnits` (`ALL`, `CPUAndGPU`, `CPUAndNeuralEngine`, `CPUOnly`) |
| `directml` | none |
| `cpu` | none |

`device_id` is refused for each EP. Use `device_key`.

## Exit codes of `skellytracker-eps`

| Code | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Meaning | ok | failure | usage, refused key or option | EP not available | session not created | GPU memory exhausted | cancelled |
