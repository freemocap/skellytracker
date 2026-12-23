"""Run the conformance suites of skellyspecs against this repository.

Each implementing repository has a copy of this file in its tests, as `test_skellyspecs.py`. The
source is `tools/conformance_launcher.py` of skellyspecs. Do not edit the copy: the runner fails when
it differs from the source at the default pin. `implementer-guide.md` of skellyspecs gives the rules.

The table `[tool.skellyspecs]` of `pyproject.toml` gives the default pin, the suites and the declared
format versions. A suite can have its own pin. The launcher exports each pinned commit to a temporary
folder and starts the runner of the default pin. So the branch and the edits of a local skellyspecs
checkout do not change the result. A warning tells when a format has a newer version.

It takes each commit from the first of these places that holds it: the folder in `SKELLYSPECS_DIR`,
`.skellyspecs/` of this repository, and the sibling checkout `../skellyspecs`. With none of them, the
tests are skipped on a developer system and fail in CI. To get the commits, run this file:

    python <path of this file> fetch
"""

import io
import os
import subprocess
import sys
import tarfile
import tomllib
import warnings
from pathlib import Path

import pytest


def project() -> tuple[Path, dict]:
    """The repository of this file, and its table `[tool.skellyspecs]`."""
    for folder in Path(__file__).resolve().parents:
        if (folder / "pyproject.toml").is_file():
            table = tomllib.loads((folder / "pyproject.toml").read_text(encoding="utf-8")).get("tool", {}).get("skellyspecs")
            if table:
                return folder, table
    raise SystemExit("no pyproject.toml above this file has the table [tool.skellyspecs]")


ROOT, TABLE = project()


def git(folder: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(folder), *args], capture_output=True, check=False)  # noqa: S603, S607


def commits() -> list[str]:
    """Each pinned commit. The default commit is the first."""
    return list(dict.fromkeys([TABLE["commit"], *(suite["commit"] for suite in TABLE["suite"] if "commit" in suite)]))


def source(commit: str) -> Path | None:
    """The first folder that holds the commit."""
    given = os.environ.get("SKELLYSPECS_DIR")
    for folder in (*([Path(given)] if given else []), ROOT / ".skellyspecs", ROOT.parent / "skellyspecs"):
        if folder.is_dir() and git(folder, "cat-file", "-e", f"{commit}^{{commit}}").returncode == 0:
            return folder
    return None


def fetch() -> int:
    """Get only the pinned commits into `.skellyspecs/`, a bare repository that git ignores."""
    folder = ROOT / ".skellyspecs"
    for commit in commits():
        if source(commit) is not None:
            continue
        folder.mkdir(exist_ok=True)
        (folder / ".gitignore").write_text("*\n", encoding="utf-8")
        for args in (("init", "--quiet", "--bare"), ("fetch", "--quiet", "--depth", "1", TABLE["repository"], commit)):
            done = git(folder, *args)
            if done.returncode != 0:
                print(done.stderr.decode(errors="replace"), file=sys.stderr)
                return 1
    return 0


@pytest.fixture(scope="module")
def trees(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A folder with the files of skellyspecs at each pinned commit, and `newest/formats.toml` of a local checkout."""
    folder = tmp_path_factory.mktemp("skellyspecs")
    for commit in commits():
        found = source(commit)
        if found is None:
            message = f"no checkout holds skellyspecs {commit}; run `python {Path(__file__).relative_to(ROOT).as_posix()} fetch`"
            pytest.fail(message, pytrace=False) if os.environ.get("CI") else pytest.skip(message)
        done = git(found, "archive", "--format=tar", commit)
        assert done.returncode == 0, done.stderr.decode(errors="replace")
        with tarfile.open(fileobj=io.BytesIO(done.stdout)) as archive:
            archive.extractall(folder / commit, filter="data")
    head = git(source(TABLE["commit"]), "show", "HEAD:formats.toml")
    if head.returncode == 0:
        (folder / "newest").mkdir()
        (folder / "newest" / "formats.toml").write_bytes(head.stdout)
    return folder


def run(trees: Path, *args: str) -> str:
    command = [sys.executable, str(trees / TABLE["commit"] / "tools" / "run_conformance.py"), "--project", str(ROOT), "--trees", str(trees), *args]
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)  # noqa: S603
    assert done.returncode == 0, f"{done.stdout}\n{done.stderr}"
    return done.stdout


def test_format_versions(trees: Path) -> None:
    newest = trees / "newest" / "formats.toml"
    output = run(trees, "--launcher", __file__, *(["--newest", str(newest)] if newest.is_file() else []))
    for line in output.splitlines():
        if line.startswith("notice: "):
            warnings.warn(line, stacklevel=1)


@pytest.mark.parametrize("suite", [suite["name"] for suite in TABLE["suite"]])
def test_skellyspecs(trees: Path, suite: str) -> None:
    run(trees, suite)


if __name__ == "__main__":
    sys.exit(fetch() if sys.argv[1:] == ["fetch"] else __doc__)
