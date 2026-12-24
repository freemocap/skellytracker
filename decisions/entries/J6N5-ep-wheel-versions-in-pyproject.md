# J6N5 — EP wheel versions in `pyproject.toml`; `ep_lock.yaml` made from `uv.lock`

**Status:** absorbed into [`skellytracker/AGENTS.md#onnx-runtime`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/AGENTS.md#onnx-runtime), [`AGENTS.md#2-skills`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/AGENTS.md#2-skills), [`change-ep-versions`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/.claude/skills/change-ep-versions/SKILL.md#change-a-version-of-an-ep-wheel-or-of-onnx-runtime), [`tools/ep_catalog.py`](../../tools/ep_catalog.py), [`tools/tests/test_dependency_pins.py`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/tools/tests/test_dependency_pins.py), [`pyproject.toml`](../../pyproject.toml), [`sidecar-implementation-plan.md#26-ep-install-from-one-source-and-the-offline-installers`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/specs/sidecar-implementation-plan.md#26-ep-install-from-one-source-and-the-offline-installers), 2026-12-07 (PR: pending). Accepted 2026-12-07 (user).

This entry changes the rule "Do not add a GPU package to `pyproject.toml`" of
[ONNX Runtime](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/skellytracker/AGENTS.md#onnx-runtime) and the catalog files of item 1 of
[ADR-1N9Y](1N9Y-ep-store-install-and-certification-consolidation.md). Each other part stays. The
commit that implements item 1 changes the text of the rule.

## Decision

1. **One place.** The version of an EP wheel is only in a dependency group of `pyproject.toml`
   whose name starts with `ep-`: `ep-cuda`, `ep-trt-rtx`, `ep-gpu-jpeg` and `ep-migraphx`, and
   `ep-openvino` for the test pack of CI. The
   first entry of a group is the plugin wheel. The order of a group is the wheel order of its
   pack. No extra and no base dependency holds a GPU package. A default `uv sync` must install no
   such group. The metadata of a built wheel of the package must name no GPU package: a test
   checks this.
2. **Made files.** `uv lock` makes `uv.lock`. `tools/ep_catalog.py --refresh` makes
   `ep_lock.yaml` from `uv.lock`: the version, the address, the sha256 and the size of each
   wheel of a group. A pack holds only the entries of its group, not their dependencies. The tool
   reads the file list of each wheel from its index. It downloads a wheel only when `uv.lock`
   gives no hash for it, and then writes the sha256 of the bytes. `ep_lock.yaml` also holds
   `ort_core`, from the pins of ONNX Runtime in `uv.lock`, the index of each wheel, and `indexes`,
   from the indexes of `pyproject.toml`. No person edits the two files.
3. **Catalog.** `ep_catalog.yaml` holds no version, no package name, no index and no `ort_core`.
   A pack row names its group. The catalog loader fills these values from `ep_lock.yaml`.
4. **Guards.** Each of these tells a person or an agent to make the two files again:
   - a comment above the groups in `pyproject.toml`;
   - a pre-commit hook that runs `tools/ep_catalog.py --check` for a commit that holds
     `pyproject.toml`, `uv.lock`, `ep_catalog.yaml` or `ep_lock.yaml`, and stops the commit when
     `ep_lock.yaml` does not agree with `uv.lock`;
   - a skill `change-ep-versions`, with a row in the skills table of `AGENTS.md` and a rule in
     `AGENTS.md` to load it before a change of a version of an EP wheel or of ONNX Runtime;
   - a hook of the agent that tells it to load the skill when it edits `pyproject.toml`. The
     skill gives the text of the hook. `.claude/settings.json` stays a file that git ignores, so
     each checkout adds the hook by hand.
5. **Development system.** A developer installs a GPU EP into the EP store with
   `skellytracker-eps install`, as a user does. No environment holds a GPU wheel. The extra
   `mediapipe` does not change.
6. **Later.** The skill grows into a general skill: it checks that a version of an EP or of ONNX
   Runtime works on each platform before a change.

## Reason

- The user wants one place to edit, with uv as the resolver, and the standard wheel of each
  vendor with no change.
- With the store on a development system, a developer runs the install path of a user.
- A tracked settings file with a hook runs a command on the system of each person who opens the
  repository with the agent, and a pull request can change it. The user ruled that it stays local.

## Consequences

- `--refresh` always uses the network. `--check` uses none.
- The table `[tool.uv]` gets `override-dependencies` for `onnxruntime`: the lock must hold one
  ONNX Runtime version when an EP wheel declares an other range.
- The new field `group` changes `store.entry_digest()` of a pack. A local verdict of a store then
  needs a new verification.

## Evidence

- `set_hash()` of `skellytracker/core/eps/evidence.py` hashes `ort_core` and the file name and
  the sha256 of each wheel of each `ready` pack. It does not read the version of a pack row. Thus
  the rows of `ep_evidence.yaml` stay valid when the wheels do not change.
- `_unpack()` of `skellytracker/core/eps/installer.py` unpacks a wheel with its folder tree and
  uses no declared dependency.

## Alternatives rejected

- **GPU wheels as extras, installed by uv into the environment.** A frozen application has no
  environment that uv can change, so the store must stay. Two paths would then exist.
- **The catalog stays the source.** The version of ONNX Runtime is then in `pyproject.toml` and
  the EP versions are in the catalog: two places.

## Not repeated

- `uv.lock` records no hash for a wheel of an index that gives none. Do not take a missing hash
  as an error of the lock.

## Open work

The stage [2.6](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/specs/sidecar-implementation-plan.md#26-ep-install-from-one-source-and-the-offline-installers)
of the implementation plan.
