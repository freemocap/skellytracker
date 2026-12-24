"""Tests of `tools/ep_catalog.py`: the offline check, and the refresh from a fake pyproject.toml and a fake uv.lock."""

import copy
import hashlib
import importlib.util
import io
import json
import tomllib
import zipfile
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("ep_catalog", ROOT / "tools" / "ep_catalog.py")
ep_catalog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ep_catalog)

CATALOG_TEXT = (ep_catalog.EPS / "ep_catalog.yaml").read_text(encoding="utf-8")
PYPROJECT = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
UV_LOCK = (ROOT / "uv.lock").read_text(encoding="utf-8")


def load() -> tuple[dict, dict]:
    return yaml.safe_load(CATALOG_TEXT), yaml.safe_load((ep_catalog.EPS / "ep_lock.yaml").read_text(encoding="utf-8"))


def problems(catalog: dict, lock: dict, pyproject: str = PYPROJECT, uv_lock: str = UV_LOCK) -> list[str]:
    lock["content_sha256"] = ep_catalog.content_sha256(lock)  # each test finds its own defect, not only an edited lock
    return ep_catalog.check(catalog, lock, CATALOG_TEXT, pyproject, uv_lock)


def test_the_catalog_and_the_lock_pass_offline():
    assert problems(*load()) == []
    assert ep_catalog.main(["--check"]) == 0


def test_the_revision_does_not_depend_on_the_line_ends():
    assert ep_catalog.revision_of(CATALOG_TEXT.replace("\n", "\r\n")) == ep_catalog.revision_of(CATALOG_TEXT)


def break_pin(catalog, lock):
    lock["ort_core"]["version"] = "1.29.0"


def break_windows_pin(catalog, lock):
    lock["ort_core"]["windows"]["version"] = "1.30.0"


def break_catalog_version(catalog, lock):
    catalog["eps"]["cuda"]["packs"][0]["version"] = "0.2.0"  # ADR-J6N5 item 3: the version is only in pyproject.toml


def break_catalog_ort_core(catalog, lock):
    catalog["ort_core"] = lock["ort_core"]


def break_no_group(catalog, lock):
    del catalog["eps"]["cuda"]["packs"][0]["group"]


def break_other_group(catalog, lock):
    catalog["eps"]["cuda"]["packs"][0]["group"] = "dev"


def break_lock_version(catalog, lock):
    lock["packs"]["cuda-cu13"]["win_amd64"]["wheels"][1]["version"] = "13.8.0.3"  # the lock is older than uv.lock


def break_lock_order(catalog, lock):
    lock["packs"]["cuda-cu13"]["win_amd64"]["wheels"].reverse()


def break_lock_sha(catalog, lock):
    lock["packs"]["trt-rtx-cu13"]["win_amd64"]["wheels"][0]["sha256"] = "0" * 64


def break_lock_indexes(catalog, lock):
    del lock["indexes"]["amd-ort"]


def break_group(catalog, lock):
    catalog["eps"]["cuda"]["packs"].append(dict(catalog["eps"]["cuda"]["packs"][0], id="cuda-2", exclusive_group="other"))


def break_darwin(catalog, lock):
    catalog["platforms"].append("macosx_arm64")


def break_reserved(catalog, lock):
    catalog["eps"]["openvino"]["packs"] = catalog["eps"]["openvino"]["test_packs"]


def break_evidence(catalog, lock):
    del catalog["hardware_classes"][0]["ranking_evidence"]


def break_candidate(catalog, lock):
    catalog["hardware_classes"][0]["candidates"] = ["openvino", "cpu"]


def break_device_id(catalog, lock):
    catalog["eps"]["cuda"]["options"]["allowed"]["device_id"] = ["0"]


def break_url(catalog, lock):
    wheel = lock["packs"]["trt-rtx-cu13"]["win_amd64"]["wheels"][0]
    wheel["url"] = wheel["url"].replace("https://", "http://")


def break_sha(catalog, lock):
    lock["packs"]["cuda-cu13"]["win_amd64"]["wheels"][0]["sha256"] = "abc"


def break_lock_row(catalog, lock):
    del lock["packs"]["cuda-cu13"]["manylinux_x86_64"]


def break_revision(catalog, lock):
    lock["catalog_revision"] = "0" * 64


def break_successor(catalog, lock):
    catalog["legacy_keys"]["directml"] = ["trt"]  # a reserved key


def break_unknown_successor(catalog, lock):
    catalog["legacy_keys"]["cuda"] = ["trt-rtx", "tensorrt"]


def break_status(catalog, lock):
    catalog["eps"]["directml"]["status"] = "field_test"  # a typo: the opt-in would not apply


def break_newer_version(catalog, lock):
    catalog["eps"]["cuda"]["packs"][0]["newer_versions"] = [{"version": "0.1.0", "ort": {"verified_by_us": ["1.30.0"]}}]


def break_newer_dependency(catalog, lock):
    catalog["eps"]["cuda"]["packs"][0]["newer_versions"] = [{"version": "0.3.0", "ort": {}, "dependency_wheels": {"other": "1.0"}}]


def break_windows_ml_name(catalog, lock):
    del catalog["eps"]["amdgpu"]["ep_name"]


def break_plugin_without_route(catalog, lock):
    del catalog["eps"]["amdgpu"]["windows_ml"]


def break_linux_lock_row(catalog, lock):
    del lock["packs"]["migraphx-rocm10.2"]["manylinux_x86_64"]


def test_a_linux_only_pack_needs_no_windows_lock_row_and_a_local_version_is_exact():
    catalog, lock = load()
    pack = catalog["eps"]["migraphx"]["packs"][0]
    assert ep_catalog.group_pins(pack, tomllib.loads(PYPROJECT))[0] == ("onnxruntime-ep-migraphx", "1.0.0+rocm10.2.0")
    assert ep_catalog.group_pins(pack, tomllib.loads(PYPROJECT), "win_amd64") == [] and set(lock["packs"]["migraphx-rocm10.2"]) == {"manylinux_x86_64"}
    assert ep_catalog.pack_platforms(pack, catalog["platforms"]) == ["manylinux_x86_64"] and problems(catalog, lock) == []


def test_a_newer_versions_row_with_a_claim_passes():
    catalog, lock = load()
    catalog["eps"]["cuda"]["packs"][0]["newer_versions"] = [{"version": "0.10.0", "ort": {"verified_by_us": ["1.31.1"]},
                                                              "dependency_wheels": {"nvidia-cublas": "13.9.0.1"}}]
    assert problems(catalog, lock) == []


@pytest.mark.parametrize("change", [break_pin, break_windows_pin, break_catalog_version, break_catalog_ort_core, break_no_group,
                                    break_other_group, break_lock_version, break_lock_order, break_lock_sha, break_lock_indexes, break_group, break_darwin, break_reserved, break_evidence, break_candidate,
                                    break_device_id, break_url, break_sha, break_lock_row, break_revision,
                                    break_successor, break_unknown_successor, break_status, break_newer_version, break_newer_dependency,
                                    break_windows_ml_name,
                                    break_plugin_without_route, break_linux_lock_row],
                         ids=lambda change: change.__name__)
def test_check_finds_each_defect(change):
    catalog, lock = (copy.deepcopy(part) for part in load())
    change(catalog, lock)
    assert len(problems(catalog, lock)) >= 1


@pytest.mark.parametrize(("old", "new", "text"), [
    ('"nvidia-cublas==13.8.0.4 ;', '"nvidia-cublas==13.8.0.5 ;', "uv.lock has no wheel of nvidia-cublas==13.8.0.5"),  # no `uv lock` after the edit
    ('"nvidia-cublas==13.8.0.4 ;', '"nvidia-cublas>=13.8.0.4 ;', "is not one exact pin"),
    ("ep-openvino = [", "ep-other = [", "the group ep-other has no pack"),
], ids=["not-locked", "range", "group-without-pack"])
def test_check_finds_a_group_of_pyproject_that_the_lock_does_not_follow(old, new, text):
    assert PYPROJECT.count(old) == 1
    found = problems(*load(), pyproject=PYPROJECT.replace(old, new))
    assert any(text in problem for problem in found), found


LINUX_PIN, WINDOWS_PIN = '"onnxruntime==1.30.0 ;', '"onnxruntime-windowsml==1.30.0.202609102321 ;'
TRT = "onnxruntime-ep-nv-tensorrt-rtx-cu13==0.5.0 ; sys_platform "


@pytest.mark.parametrize(("changes", "text"), [
    ([(LINUX_PIN, '"onnxruntime==1.30.1 ;')], "not one exact release on each OS"),  # `dependencies` and the override
    ([(WINDOWS_PIN, '"onnxruntime-windowsml==1.30.1.202610302006 ;')], "not one exact release on each OS"),
    ([(LINUX_PIN, '"onnxruntime>=1.30.0 ;')], "not one exact release on each OS"),
    ([(LINUX_PIN, '"onnxruntime==1.30.0 ; sys_platform == \'linux\'", "onnxruntime==1.29.0 ; sys_platform == \'darwin\' and')], "not one exact release"),
    ([("    " + LINUX_PIN, '    "onnxruntime==1.31.1 ;'), (WINDOWS_PIN, '"onnxruntime-windowsml==1.31.1.1 ;')], "override-dependencies"),
    ([('override-dependencies = ["onnxruntime==1.30.0', 'override-dependencies = ["onnxruntime==1.31.1')], "override-dependencies"),
    ([(f"[\"{TRT}!= 'darwin'\"]", f"[\"{TRT}== 'win32'\", \"{TRT.replace('0.5.0', '0.4.0')}== 'linux'\"]")], "two versions"),
    ([(LINUX_PIN, '"onnxruntime==1.31.1 ;'), (WINDOWS_PIN, '"onnxruntime-windowsml==1.31.1.1 ;')], "cuda/cuda-cu13: the `ort` claim"),
], ids=["linux-and-mac-only", "windows-only", "range", "mac-only", "not-the-override", "override-only", "ep-differs-by-os", "ep-not-tested"])
def test_lockstep_fails_also_when_the_locks_follow_the_change(changes, text):
    changed = PYPROJECT
    for old, new in changes:
        assert old in changed
        changed = changed.replace(old, new)
    found = ep_catalog.lockstep_problems(*load(), tomllib.loads(changed))
    assert any(text in problem for problem in found), found


def test_a_field_test_pack_can_be_behind():
    catalog, lock = load()
    assert ep_catalog.lockstep_problems(catalog, lock, tomllib.loads(PYPROJECT)) == []  # AMD tested MIGraphX with 1.29 only
    catalog["eps"]["migraphx"]["packs"][0]["status"] = "ready"
    assert any("migraphx" in problem for problem in ep_catalog.lockstep_problems(catalog, lock, tomllib.loads(PYPROJECT)))


@pytest.mark.parametrize("edit", [
    lambda row: row["preload"].reverse(),
    lambda row: row.update(library="other.so"),
    lambda row: row["wheels"][0].update(sha256="a" * 64),
], ids=["preload", "library", "sha256"])
def test_check_finds_an_edit_by_hand_that_uv_lock_cannot_show(edit):
    catalog, lock = load()
    edit(lock["packs"]["trt-rtx-cu13"]["manylinux_x86_64"])
    assert any("edited by hand" in problem for problem in ep_catalog.check(catalog, lock, CATALOG_TEXT, PYPROJECT, UV_LOCK))


def wheel_bytes(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


FAKE_CATALOG = {
    "platforms": ["win_amd64", "manylinux_x86_64"],
    "eps": {"fake": {"kind": "plugin", "packs": [{
        "id": "fake-pack", "group": "ep-fake", "ep_name": "FakeExecutionProvider",
        "library": {"win_amd64": "fake.dll", "manylinux_x86_64": "libfake.so"}, "preload_own": ["libown.so"]}]}},
}
FAKE_GROUPS = {"ep-fake": ["fake-ep==1.0", "fake-dep==2.0", "fake-rt==3.0 ; sys_platform == 'linux'"]}
FAKE_FILES = {
    "fake_ep-1.0-py3-none-win_amd64.whl": wheel_bytes({"fake_ep/fake.dll": b"dll", "fake_ep-1.0.dist-info/LICENSE": b"l"}),
    "fake_ep-1.0-py3-none-manylinux_2_28_x86_64.whl": wheel_bytes({"fake_ep/libfake.so": b"so", "fake_ep/libown.so.1.2.3": b"o"}),
    "fake_dep-2.0-py3-none-win_amd64.whl": wheel_bytes({"dep/bin/dep.dll": b"12345"}),
    "fake_dep-2.0-py3-none-manylinux_2_27_x86_64.whl": wheel_bytes({"dep/lib/libdep.so.2": b"1", "dep/lib/libcublasLt.so.13": b"2"}),
    "fake_rt-3.0-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl": wheel_bytes({"rt/lib/libcudart.so.13": b"3"}),
}


class FakeProject:
    """A pyproject.toml, a uv.lock and the files of one index `test`. Without `hashes`, uv.lock gives only the URL of a wheel."""

    def __init__(self, groups: dict, files: dict[str, bytes], hashes: bool = True, scheme: str = "https") -> None:
        self.pyproject_text = "[dependency-groups]\n" + "".join(f"{name} = {json.dumps(entries)}\n" for name, entries in groups.items())
        self.pyproject_text += '[[tool.uv.index]]\nname = "test"\nurl = "https://index.test/simple/"\n'
        self.pyproject = tomllib.loads(self.pyproject_text)
        self.site, self.downloads, packages = {}, [], {}
        for name, data in files.items():
            distribution, version = name.split("-")[:2]
            url = f"{scheme}://files.test/{name.replace('+', '%2B')}"  # `+` as `%2B`, as in the uv.lock of the AMD index
            self.site[url] = data
            wheel = {"url": url} | ({"hash": "sha256:" + hashlib.sha256(data).hexdigest(), "size": len(data)} if hashes else {})
            packages.setdefault((distribution, version), {"name": distribution.replace("_", "-"), "version": version,
                                                          "source": {"registry": "https://index.test/simple"}, "wheels": []})["wheels"].append(wheel)
        core = [{"name": "onnxruntime", "version": "1.0"}, {"name": "onnxruntime-windowsml", "version": "1.0.1"}]
        self.uv_lock = {"package": [*core, *packages.values()]}

    def get(self, url: str) -> bytes:
        self.downloads.append(url)
        return self.site[url]

    def refresh(self, catalog: dict, cache: Path) -> dict:
        return ep_catalog.refresh(catalog, "text", cache, self.pyproject, self.uv_lock, self.get, lambda url, start, end: self.site[url][start:end + 1])


def test_refresh_reads_the_groups_and_uv_lock_and_downloads_no_wheel_with_a_hash(tmp_path):
    project = FakeProject(FAKE_GROUPS, FAKE_FILES)
    first = project.refresh(FAKE_CATALOG, tmp_path)
    assert project.refresh(FAKE_CATALOG, tmp_path) == first and project.downloads == [] and list(tmp_path.iterdir()) == []
    windows, linux = first["packs"]["fake-pack"]["win_amd64"], first["packs"]["fake-pack"]["manylinux_x86_64"]
    assert windows["library"] == "fake_ep/fake.dll" and windows["path_dirs"] == ["dep/bin"]
    assert linux["library"] == "fake_ep/libfake.so" and linux["preload"] == [
        "fake_ep/libown.so.1.2.3", "rt/lib/libcudart.so.13", "dep/lib/libcublasLt.so.13", "dep/lib/libdep.so.2"]
    assert [wheel["package"] for wheel in linux["wheels"]] == ["fake-ep", "fake-dep", "fake-rt"]  # the order of the group
    assert [wheel["package"] for wheel in windows["wheels"]] == ["fake-ep", "fake-dep"]  # the marker: a Linux wheel only
    assert [wheel["unpacked_bytes"] for wheel in windows["wheels"]] == [4, 5]
    assert all(wheel["sha256"] == hashlib.sha256(project.site[wheel["url"]]).hexdigest() and wheel["index"] == "test"
               and wheel["index_hash"] == "sha256" for wheel in windows["wheels"])
    assert windows["download_bytes"] == sum(len(project.site[wheel["url"]]) for wheel in windows["wheels"])
    assert first["catalog_revision"] == ep_catalog.revision_of("text")
    assert first["content_sha256"] == ep_catalog.content_sha256(yaml.safe_load(yaml.safe_dump(first)))  # the same after the file
    assert first["indexes"] == {"pypi": "https://pypi.org/simple/", "test": "https://index.test/simple/"}


def test_ort_core_comes_from_the_pins_of_uv_lock():
    lock = {"package": [{"name": "onnxruntime", "version": "1.30.0"}, {"name": "onnxruntime-windowsml", "version": "1.30.0.1"}]}
    assert ep_catalog.ort_core_of(lock) == {"package": "onnxruntime", "version": "1.30.0",
                                            "windows": {"package": "onnxruntime-windowsml", "version": "1.30.0.1"}}
    assert ep_catalog.ort_core_of(tomllib.loads(UV_LOCK)) == load()[1]["ort_core"]


def test_refresh_takes_the_cp313_wheel_and_the_explicit_dependency_preload(tmp_path):
    """ADR-XSE7: one wheel for each Python, a local version, a Linux-only pack, `preload_dependencies`, and no sha256 in uv.lock."""
    catalog = {"platforms": ["win_amd64", "manylinux_x86_64"],
               "eps": {"m": {"kind": "plugin", "packs": [{
                   "id": "m-10.0", "group": "ep-m", "ep_name": "MEP",
                   "library": {"manylinux_x86_64": "libm-ep.so"}, "preload_dependencies": ["libm_c.so"]}]}}}
    files = {f"m_ep-1.0.0+rocm10.0.0-{tag}-{tag}-manylinux_2_28_x86_64.whl": wheel_bytes({"m_ep/libm-ep.so": tag.encode()})
             for tag in ("cp311", "cp313", "cp314")}
    files["m_libs-2.17.0+rocm10.0.0-py3-none-manylinux_2_28_x86_64.whl"] = wheel_bytes(
        {"m_libs/libm_c.so.3": b"c", "m_libs/libm.so.2017000": b"m", "m_libs/libm_py_3.10.so": b"p"})
    groups = {"ep-m": ["m-ep==1.0.0+rocm10.0.0 ; sys_platform == 'linux'", "m-libs==2.17.0+rocm10.0.0 ; sys_platform == 'linux'"]}
    project = FakeProject(groups, files, hashes=False)
    lock = project.refresh(catalog, tmp_path)
    (row,) = lock["packs"]["m-10.0"].values()
    assert set(lock["packs"]["m-10.0"]) == {"manylinux_x86_64"} and row["preload"] == ["m_libs/libm_c.so.3"]
    assert row["wheels"][0]["filename"] == "m_ep-1.0.0+rocm10.0.0-cp313-cp313-manylinux_2_28_x86_64.whl"
    assert row["wheels"][0]["index_hash"] == "none" and row["wheels"][0]["url"].endswith("%2Brocm10.0.0-cp313-cp313-manylinux_2_28_x86_64.whl")
    # with no sha256 in uv.lock, the tool downloads the wheel and writes the sha256 of the bytes
    assert row["wheels"][0]["sha256"] == hashlib.sha256(files[row["wheels"][0]["filename"]]).hexdigest() and len(project.downloads) == 2
    catalog["eps"]["m"]["packs"][0]["preload_dependencies"] = []
    assert next(iter(project.refresh(catalog, tmp_path)["packs"]["m-10.0"].values()))["preload"] == []


def test_refresh_refuses_a_sha_mismatch_and_an_http_url(tmp_path):
    project = FakeProject(FAKE_GROUPS, FAKE_FILES)
    name = "fake_dep-2.0-py3-none-win_amd64.whl"
    (tmp_path / name).write_bytes(FAKE_FILES[name] + b"x")  # a file of the cache folder is read whole
    with pytest.raises(ValueError, match="sha256"):
        project.refresh(FAKE_CATALOG, tmp_path)
    assert not (tmp_path / name).exists()
    with pytest.raises(ValueError, match="https"):
        FakeProject(FAKE_GROUPS, FAKE_FILES, scheme="http").refresh(FAKE_CATALOG, tmp_path)
    with pytest.raises(ValueError, match="https"):
        ep_catalog.http_get("http://index.test/simple/")
    with pytest.raises(ValueError, match="https"):
        ep_catalog.http_range("http://index.test/file.whl", 0, 1)


def test_only_the_ep_groups_name_a_gpu_package():
    """ADR-J6N5 item 1: no base dependency and no extra holds a wheel of an `ep-` group, the metadata of the built
    package names none, and a default `uv sync` installs no `ep-` group."""
    from importlib.metadata import requires

    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    pyproject = tomllib.loads(PYPROJECT)
    groups = {name: entries for name, entries in pyproject["dependency-groups"].items() if name.startswith("ep-")}
    gpu = {canonicalize_name(Requirement(entry).name) for entries in groups.values() for entry in entries}
    assert {"onnxruntime-ep-cuda13", "nvidia-cublas", "migraphx-libs"} <= gpu
    declared = [*pyproject["project"]["dependencies"], *(e for extra in pyproject["project"]["optional-dependencies"].values() for e in extra)]
    built = requires("skellytracker") or []  # the metadata that the build backend made for this environment
    assert built and not gpu & {canonicalize_name(Requirement(entry).name) for entry in [*declared, *built]}
    assert not set(groups) & set(pyproject["tool"]["uv"]["default-groups"])
