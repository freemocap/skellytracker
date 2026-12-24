"""The model sources and the `source` and `channel` of a catalog entry (decision T0C1), with no network."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from skellytracker.core.detectors import (
    ModelSourceError,
    add_model_source,
    catalog,
    list_detectors,
    list_model_sources,
    refresh_model_source,
    remove_model_source,
    source_refresh,
    sources,
)
from skellytracker.core.pipelines import list_pipelines
from skellytracker.tests.detectors.test_catalog import (  # noqa: F401 - fixtures
    BASES,
    DEMO,
    all_sections,
    onnx_entries,
    private_hash_cache,
    put,
)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "user"


def test_the_project_sources_are_prod_and_experimental_and_the_user_adds_and_removes_sources(root: Path, tmp_path: Path) -> None:
    project = list_model_sources(root)
    assert [(source.name, source.channel, source.repository.split("/")[1]) for source in project] == [
        ("prod", "prod", "freemocap"),
        ("experimental", "experimental", "freemocap-experimental"),
    ]
    assert project[0].root == tmp_path / "sources" / "prod" and project[0].folder is None

    folder = tmp_path / "lab models"
    folder.mkdir()
    added = add_model_source("lab", folder=folder, user_root=root)
    assert (added.channel, added.root, added.repository) == ("user", folder, None)
    remote = add_model_source("lab-hf", repository="https://huggingface.co/owner/name/", user_root=root)
    assert (remote.channel, remote.root, remote.repository) == ("user", tmp_path / "sources" / "lab-hf", "owner/name")
    assert [source.name for source in list_model_sources(root)] == ["prod", "experimental", "lab", "lab-hf"]
    assert (tmp_path / sources.USER_SOURCES_FILE).is_file() and not (tmp_path / "sources").exists()

    remove_model_source("lab", root)
    assert [source.name for source in list_model_sources(root)] == ["prod", "experimental", "lab-hf"]
    assert folder.is_dir()  # a remove deletes no file


@pytest.mark.parametrize(
    ("name", "options", "message"),
    [
        ("prod", {"repository": "owner/name"}, "reserved"),
        ("user", {"repository": "owner/name"}, "reserved"),
        ("Lab", {"repository": "owner/name"}, "lower-case"),
        ("lab", {}, "exactly one"),
        ("lab", {"folder": "FOLDER", "repository": "owner/name"}, "exactly one"),
        ("lab", {"repository": "https://example.org/models"}, "<owner>/<name>"),
        ("lab", {"folder": "MISSING"}, "not an existing folder"),
    ],
)
def test_a_source_that_is_not_valid_is_refused_and_writes_nothing(root: Path, tmp_path: Path, name: str, options: dict, message: str) -> None:
    (tmp_path / "FOLDER").mkdir()
    options = {field: str(tmp_path / value) if field == "folder" else value for field, value in options.items()}
    with pytest.raises(ModelSourceError, match=message):
        add_model_source(name, user_root=root, **options)
    assert not (tmp_path / sources.USER_SOURCES_FILE).exists()
    with pytest.raises(ModelSourceError, match="no source"):
        remove_model_source("lab", root)


def test_a_sources_file_with_a_fault_is_an_error_that_names_the_file(root: Path, tmp_path: Path) -> None:
    (tmp_path / sources.USER_SOURCES_FILE).write_text("sources: {lab: {folder: relative/path}}\n", encoding="utf-8")
    with pytest.raises(ModelSourceError, match="absolute path"):
        list_model_sources(root)
    (tmp_path / sources.USER_SOURCES_FILE).write_text("sources: [lab]\n", encoding="utf-8")
    with pytest.raises(ModelSourceError, match="sources.yaml"):
        list_model_sources(root)


def test_each_entry_gives_the_source_and_the_channel_of_its_root(root: Path, tmp_path: Path, all_sections: None) -> None:  # noqa: F811
    folder = tmp_path / "lab"
    lab = BASES["nms"]()
    lab["source"]["name"] = "lab-exporter"
    put(folder, lab)
    put(tmp_path / "sources" / "experimental", BASES["nms"]())  # the files that a download of `experimental` wrote
    add_model_source("lab", folder=folder, user_root=root)
    found = {entry.key: (entry.source, entry.channel, entry.available) for entry in onnx_entries(root)}
    assert found["demo@lab-exporter"] == ("lab", "user", True)
    assert found["demo@demo-exporter"] == ("experimental", "experimental", True)
    static = {(entry.source, entry.channel) for entry in list_detectors(root) if entry.category != "onnx"}
    assert static == {("skellytracker", "builtin")}  # the fixture of these tests gives the catalog no package root

    pipelines = list_pipelines(root)
    assert pipelines and {(entry.source, entry.channel) for entry in pipelines} == {("skellytracker", "builtin")}


# ---------------------------------------------------------------------------------------------
# The refresh of a repository source, on a fake repository
# ---------------------------------------------------------------------------------------------

COMMIT = "c" * 40


class FakeRepository:
    """The three addresses of a Hugging Face repository that a refresh reads, with a file list of two pages."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files, self.calls, self.oids = dict(files), [], {}

    def __call__(self, url: str) -> tuple[bytes, str | None]:
        self.calls.append(url)
        base = "https://huggingface.co/"
        if url == f"{base}api/models/owner/name/revision/main":
            return json.dumps({"sha": COMMIT}).encode(), None
        tree = f"{base}api/models/owner/name/tree/{COMMIT}?recursive=true&limit=1000"
        if url.startswith(tree):
            rows = [{"type": "directory", "path": "detectors", "oid": "0" * 40}]
            rows += [{"type": "file", "path": path, "size": len(data), "oid": self.oids.get(path, source_refresh.blob_id(data))} for path, data in self.files.items()]
            half = len(rows) // 2
            return (json.dumps(rows[half:]).encode(), None) if url.endswith("&page=2") else (json.dumps(rows[:half]).encode(), tree + "&page=2")
        prefix = f"{base}owner/name/resolve/{COMMIT}/"
        assert url.startswith(prefix), url
        return self.files[url[len(prefix) :]], None


def test_a_refresh_writes_the_yaml_files_of_the_head_commit_and_nothing_else(root: Path, tmp_path: Path, all_sections: None) -> None:  # noqa: F811
    made = put(tmp_path / "made", BASES["nms"]())
    pipeline = b"pipeline_id: remote\n"
    repository = FakeRepository({
        DEMO: made.read_bytes(),
        "pipelines/remote.pipeline.yaml": pipeline,
        "detectors/object_detectors/demo/demo-n_b3_fp32.onnx": b"an ONNX file",
        "../escape.yaml": b"a: 1\n",
        ".hidden/x.yaml": b"a: 1\n",
        "README.md": b"text",
    })
    source = add_model_source("lab-hf", repository="owner/name", user_root=root)
    assert (source.commit, source.fetched_at) == (None, None)  # not fetched

    result = refresh_model_source("lab-hf", root, get=repository)
    assert (result.commit, result.downloaded, result.deleted, result.unchanged) == (COMMIT, (DEMO, "pipelines/remote.pipeline.yaml"), (), 0)
    assert sorted(path.relative_to(source.root).as_posix() for path in source.root.rglob("*") if path.is_file()) == [DEMO, "pipelines/remote.pipeline.yaml", "source.json"]
    assert not (tmp_path / "sources" / "escape.yaml").exists()
    (fetched,) = [found for found in list_model_sources(root) if found.name == "lab-hf"]
    assert fetched.commit == COMMIT and fetched.fetched_at is not None
    (entry,) = onnx_entries(root)  # the sidecar is in the catalog; its ONNX file is not downloaded
    assert (entry.source, entry.channel, entry.available) == ("lab-hf", "user", False) and "is not on this system" in entry.unavailable_reason

    del repository.files["pipelines/remote.pipeline.yaml"]
    repository.calls.clear()
    again = refresh_model_source("lab-hf", root, get=repository)
    assert (again.downloaded, again.deleted, again.unchanged) == ((), ("pipelines/remote.pipeline.yaml",), 1)
    assert not any("/resolve/" in url for url in repository.calls)  # a file with the same content has no download


def test_a_refresh_with_a_wrong_file_or_a_wrong_source_changes_nothing(root: Path, tmp_path: Path) -> None:
    repository = FakeRepository({"a.yaml": b"a: 1\n", "b.yaml": b"b: 2\n"})
    repository.oids["b.yaml"] = "1" * 40  # the list gives an other content id
    source = add_model_source("lab-hf", repository="owner/name", user_root=root)
    with pytest.raises(ModelSourceError, match="content id"):
        refresh_model_source("lab-hf", root, get=repository)
    assert not source.root.exists()

    repository.oids["b.yaml"] = "not an id"
    with pytest.raises(ModelSourceError, match="no content id"):
        refresh_model_source("lab-hf", root, get=repository)
    folder = tmp_path / "lab"
    folder.mkdir()
    add_model_source("lab", folder=folder, user_root=root)
    for name in ("lab", "nothing"):
        with pytest.raises(ModelSourceError, match="not a repository source"):
            refresh_model_source(name, root, get=repository)
    with pytest.raises(ModelSourceError, match="not an address of Hugging Face"):
        source_refresh.http_get("https://example.org/api/models/owner/name/revision/main")


def test_the_pin_of_prod_names_the_onnx_files_of_the_package_sidecars() -> None:
    """ADR-T0C1 item 9, ADR-6NEN: each ONNX file of a package sidecar has its size in `files` of `prod`."""
    from skellytracker.core.model_spec import load_sidecar

    (prod,) = [source for source in sources.list_model_sources() if source.name == "prod"]
    assert prod.revision is not None
    expected = set()
    for path, _, _ in catalog.discover_sidecars(catalog.PACKAGE_SIDECAR_ROOT):
        model = load_sidecar(path, catalog.PACKAGE_SIDECAR_ROOT, None)
        for size in model.sizes.values():
            for artifact in size.onnx.precision_artifacts.values():
                expected.add((path.parent / artifact.filename).relative_to(catalog.PACKAGE_SIDECAR_ROOT).as_posix())
    assert prod.files.keys() == expected and all(type(size) is int and size > 0 for size in prod.files.values())


# ---------------------------------------------------------------------------------------------
# The download plan and the download (decision T0C1 items 8 and 9)
# ---------------------------------------------------------------------------------------------


def test_the_plan_names_the_files_of_a_fetched_source_and_the_download_makes_the_model_available(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, all_sections: None  # noqa: F811
) -> None:
    from skellytracker.core.detectors import download_models, plan_model_download
    from skellytracker.core.detectors.generic import download
    from skellytracker.core.model_spec import artifacts
    from skellytracker.tests.detectors.test_catalog import KEY, ONNX, PIN
    from skellytracker.tests.detectors.test_generic_download import fake_fetch

    monkeypatch.setattr(artifacts, "download_root", lambda: tmp_path / "cache" / "models")
    made = put(tmp_path / "made", BASES["nms"]())
    name = "detectors/object_detectors/demo/demo-n_b3_fp32.onnx"
    repository = FakeRepository({DEMO: made.read_bytes(), name: ONNX})
    add_model_source("lab-hf", repository="owner/name", user_root=root)
    refresh_model_source("lab-hf", root, get=repository)

    plan = plan_model_download([PIN], root)  # no network: the fake repository gets no call
    (item,) = plan.items
    file = tmp_path / "cache" / "models" / KEY / "0.1.0" / "demo-n_b3_fp32.onnx"
    assert (item.url, item.bytes, item.path) == (f"https://huggingface.co/owner/name/resolve/{COMMIT}/{name}", len(ONNX), file)
    assert (plan.total_bytes, plan.hosts, plan.no_address) == (len(ONNX), ("huggingface.co",), ())
    assert [key for key, _ in plan.licenses] == [KEY]
    assert plan_model_download([(PIN, "n", "fp16")], root).items == ()  # no such precision: nothing to download

    calls, seen = [], []
    monkeypatch.setattr(download, "fetch", fake_fetch(ONNX, calls))
    assert download_models(plan, progress=lambda item, have: seen.append((item.filename, have))) == (file,)
    assert calls == [item.url] and seen == [("demo-n_b3_fp32.onnx", len(ONNX))] and file.read_bytes() == ONNX
    (entry,) = onnx_entries(root)
    assert entry.available and entry.artifact("n", "fp32").downloaded
    assert plan_model_download([PIN], root).items == ()
    assert download_models(plan) == (file,) and len(calls) == 1  # a present file has no second download


def test_download_models_raises_the_public_errors_for_a_cancel_and_for_a_full_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    from skellytracker.core.detectors import (
        ArtifactDownloadError,
        DownloadCancelledError,
        ModelDownloadItem,
        ModelDownloadPlan,
        download_models,
    )
    from skellytracker.core.detectors.generic import download
    from skellytracker.core.eps import _download
    from skellytracker.core.model_spec import artifacts

    monkeypatch.setattr(artifacts, "download_root", lambda: tmp_path / "models")
    file = tmp_path / "models" / "demo@lab" / "1.0.0" / "demo.onnx"
    item = ModelDownloadItem(key="demo@lab", version="1.0.0", size="n", precision="fp32", filename="demo.onnx",
                             url="https://files.example/demo.onnx", url_sha256="1" * 64, sha256="1" * 64, bytes=4, path=file)
    plan = ModelDownloadPlan(items=(item,), total_bytes=4, hosts=("files.example",), licenses=(), no_address=())
    cancel = threading.Event()
    cancel.set()
    with download.download_lock(file), pytest.raises(DownloadCancelledError):  # an other download holds the target: the wait ends
        download_models(plan, cancel=cancel)

    def full_disk(*args: object, **options: object) -> None:
        raise _download.DownloadError("disk-full", "the disk has no space for demo.onnx")

    monkeypatch.setattr(download, "fetch", full_disk)
    with pytest.raises(ArtifactDownloadError, match="disk-full") as caught:
        download_models(plan)
    assert caught.value.code == "disk-full" and not file.exists()


def test_the_plan_gives_no_address_for_a_folder_and_the_pinned_commit_of_prod_for_the_package(root: Path, all_sections: None) -> None:  # noqa: F811
    from skellytracker.core.detectors import model_download, plan_model_download
    from skellytracker.tests.detectors.test_catalog import KEY, PIN

    put(root, BASES["nms"](), files=False)
    plan = plan_model_download([PIN], root)
    assert (plan.items, plan.total_bytes, plan.no_address) == ((), 0, (f"{KEY}:demo-n_b3_fp32.onnx",))

    (builtin,) = [entry for entry in list_detectors(root) if entry.key == "charuco@skellytracker"]  # an entry of the source `skellytracker`
    found = {source.name: source for source in list_model_sources(root)}
    address, sizes = model_download._place(builtin, found)
    prod = found["prod"]
    assert address == f"{sources.HUGGING_FACE}{prod.repository}/resolve/{prod.revision}/" and sizes == prod.files != {}


def test_a_refresh_after_a_rename_of_only_the_case_keeps_the_file(root: Path) -> None:
    source = add_model_source("lab-hf", repository="owner/name", user_root=root)
    refresh_model_source("lab-hf", root, get=FakeRepository({"A/Model.yaml": b"a: 1\n"}))
    for path in ("A/model.yaml", "a/model.yaml"):
        result = refresh_model_source("lab-hf", root, get=FakeRepository({path: b"a: 1\n"}))
        assert [file.relative_to(source.root).as_posix() for file in source.root.rglob("*.yaml")] == [path] == list(result.downloaded)
