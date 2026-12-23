"""A pipeline file that no parser can read: a clear error for its load, and no effect on the other files of the catalog."""
import pytest

from skellytracker.core.pipelines import list_pipelines, load_pipeline

BAD = {
    "bad_date.pipeline.yaml": "pipeline_id: 2026-13-45\n",
    "deep.pipeline.yaml": "pipeline_id: " + "[" * 5000 + "]" * 5000 + "\n",
    "aliases.pipeline.yaml": "a0: &a0 [x, x, x, x, x, x, x, x, x, x]\n" + "".join(
        f"a{i}: &a{i} [{', '.join([f'*a{i - 1}'] * 10)}]\n" for i in range(1, 9)
    ),
}


@pytest.mark.parametrize("name", BAD)
def test_a_file_that_does_not_parse_is_a_value_error_that_names_the_file(name, tmp_path):
    path = tmp_path / name
    path.write_text(BAD[name], encoding="utf-8")
    with pytest.raises(ValueError, match=f"cannot parse {name}"):
        load_pipeline(path)


def test_a_deep_json_file_is_a_value_error(tmp_path):
    path = tmp_path / "deep.json"
    path.write_text("[" * 200_000 + "]" * 200_000, encoding="utf-8")
    with pytest.raises(ValueError, match="cannot parse deep.json"):
        load_pipeline(path)


def test_the_catalog_lists_the_other_files(tmp_path):
    expected = {entry.key for entry in list_pipelines(tmp_path)}
    folder = tmp_path / "pipelines"
    folder.mkdir()
    for name, text in BAD.items():
        (folder / name).write_text(text, encoding="utf-8")
    assert expected and {entry.key for entry in list_pipelines(tmp_path)} == expected
