"""Where an export goes, and how its files and labels get there."""
import json
import pathlib
from types import SimpleNamespace

import pytest
from roboto.exceptions import RobotoNotFoundException
from roboto_to_lerobot.output_publish import (
    DEFAULT_OUTPUT_TAGS,
    OutputDestination,
    label_dataset,
    parse_custom_fields,
    parse_tags,
    repo_id,
    resolve_output_destination,
    upload_staged_output,
)


class FakeDataset:
    def __init__(self, tags=()):
        self.dataset_id = "ds_out"
        self.tags = list(tags)
        self.calls = []
        self.uploaded = {}

    def upload_files(self, files, file_destination_paths, print_progress):
        self.calls.append("upload")
        self.uploaded = {file_destination_paths[path]: path.read_text() for path in files}

    def remove_tags(self, tags):
        self.calls.append(("remove", list(tags)))
        self.tags = [tag for tag in self.tags if tag not in tags]

    def put_tags(self, tags):
        self.calls.append(("put", list(tags)))
        self.tags = [*self.tags, *tags]


def _staged(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    output_dir = tmp_path / "output"
    staging = output_dir / "iv_abc"
    (staging / "combined" / "meta").mkdir(parents=True)
    (staging / "combined" / "meta" / "info.json").write_text("info")
    (staging / "manifest.json").write_text("manifest")
    (output_dir / ".metadata").mkdir()
    (output_dir / ".metadata" / "changeset.json").write_text("runtime's own")
    return output_dir, staging


def test_existing_dataset_gets_the_staged_files_under_the_invocation_folder(tmp_path):
    # Arrange
    output_dir, staging = _staged(tmp_path)
    dataset = FakeDataset()

    # Act
    upload_staged_output(dataset, staging, OutputDestination("iv_abc", dataset=dataset))

    # Assert
    assert dataset.uploaded == {
        "iv_abc/combined/meta/info.json": "info",
        "iv_abc/manifest.json": "manifest",
    }
    assert not staging.exists()
    assert (output_dir / ".metadata" / "changeset.json").exists()


def test_new_dataset_gets_the_lerobot_dataset_at_its_top_and_the_records_beside_it(tmp_path):
    # Arrange
    _, staging = _staged(tmp_path)
    destination = OutputDestination("iv_abc", new_dataset_name="My export")
    destination.records_dir(staging).mkdir()
    (staging / "manifest.json").rename(destination.records_dir(staging) / "manifest.json")
    (staging / "lance").mkdir()
    (staging / "lance" / "frames.lance").write_text("lance")
    dataset = FakeDataset()

    # Act
    upload_staged_output(dataset, staging, destination)

    # Assert
    assert dataset.uploaded == {
        "meta/info.json": "info",
        "roboto/manifest.json": "manifest",
        "lance/frames.lance": "lance",
    }


def test_a_tag_the_dataset_already_has_is_added_again_so_its_trigger_fires():
    # Arrange
    dataset = FakeDataset(tags=["lerobot_complete", "keep_me"])

    # Act
    label_dataset(dataset, ["lerobot_complete"], {})

    # Assert
    assert dataset.calls == [("remove", ["lerobot_complete"]), ("put", ["lerobot_complete"])]
    assert sorted(dataset.tags) == ["keep_me", "lerobot_complete"]


def test_output_tags_parameter_ignores_blanks():
    assert parse_tags(None) == []
    assert parse_tags(" , ") == []
    assert parse_tags("lerobot_complete, demo ,") == ["lerobot_complete", "demo"]


def test_output_custom_fields_parameter_is_comma_separated_name_value_pairs():
    """Entries split on commas and at their first ``=``; whitespace around names and values is dropped."""
    assert parse_custom_fields(None) == {}
    assert parse_custom_fields(" robot = arm v2 , , query=a=b,") == {"robot": "arm v2", "query": "a=b"}
    assert parse_custom_fields("robot=a,robot=b") == {"robot": "b"}


@pytest.mark.parametrize("raw", ["robot", "=arm", "robot= "])
def test_output_custom_fields_entry_without_name_or_value_fails(raw):
    with pytest.raises(ValueError, match="output_custom_fields entries must be name=value"):
        parse_custom_fields(raw)


class _Context:
    """``roboto.InvocationContext`` stand-in for an invocation with no upload destination.

    A local run has no invocation record at all.
    """

    invocation_id = "iv_abc"
    roboto_client = None

    def __init__(self, *, local_run: bool = False):
        self._local_run = local_run

    @property
    def invocation(self):
        if self._local_run:
            raise RobotoNotFoundException("no invocation record in a local run")
        return SimpleNamespace(upload_destination=None)


def test_local_run_without_invocation_record_exports_into_a_new_dataset():
    resolved = resolve_output_destination(
        _Context(local_run=True), new_dataset_name=None, collection_name="Pick and place",
    )

    assert resolved.new_dataset_name == "LeRobot export of Pick and place"


def test_new_dataset_named_after_a_long_collection_name_fits_the_dataset_name_limit():
    resolved = resolve_output_destination(_Context(), new_dataset_name=None, collection_name="x" * 200)
    # The cut falls just after the space, which is dropped.
    cut_at_space = resolve_output_destination(
        _Context(), new_dataset_name=None, collection_name="x" * 101 + " " + "y" * 50,
    )

    assert len(resolved.new_dataset_name) == 120
    assert cut_at_space.new_dataset_name == "LeRobot export of " + "x" * 101


def test_repo_id_ends_with_the_dataset_id():
    assert repo_id("Arm v2: Pick & Place", "ds_abc") == "roboto/arm-v2-pick-place-ds_abc"
    assert repo_id("***", "ds_abc") == "roboto/ds_abc"


def test_action_json_declares_the_default_output_tags_the_action_applies():
    """Roboto applies action.json's default; the action applies the same one when the parameter is absent."""
    action = json.loads((pathlib.Path(__file__).parents[1] / "action.json").read_text())
    (output_tags,) = [p for p in action["parameters"] if p["name"] == "output_tags"]

    assert output_tags["default"] == DEFAULT_OUTPUT_TAGS
