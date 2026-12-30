"""Tests that run ``main`` end to end: where an export goes, and what it holds.

Reuses the harness of ``test_episode_cache.py`` (in-memory topics, the org's
assets in a local directory, shards in-process) and adds the seams ``main``
itself needs: the invocation context (``_Context``), the datasets it
creates or exports into (``_FakeDataset``), and the collection, whose
resolved sources each test builds directly. ``test_episode_sources.py``
covers how a collection resolves into those sources.

Tests that pass ``episode_cache="true"`` run in both variants: with the
cache, both convert through the same path.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import roboto
from roboto.action_runtime import ActionRuntimeException
from roboto.domain.actions import InvocationUploadDestination, UploadDestinationType
from roboto.exceptions import (
    RobotoFeatureNotAvailableException,
    RobotoIllegalArgumentException,
)
from roboto_to_lerobot.contract_utils import load_contract
from roboto_to_lerobot.episode_sources import (
    EpisodeSource,
    PreparedScope,
    ResolvedSources,
)
from roboto_to_lerobot.subtasks import SubtaskWindow
from test_episode_cache import _CONTRACT, _DS, _SECOND, _T0, _events, _Harness, main_mod
from test_robot_type import fake_devices

_v3_only = pytest.mark.skipif(
    not main_mod._shard_path_supported(), reason="v3.0 output needs lerobot 0.6 or later",
)
_CONTRACT_ASSET = "lerobot-contracts/test_arm.yaml"
_COLLECTION_NAME = "Pick and place"
# The custom fields the test org defines for datasets.
_ORG_CUSTOM_FIELDS = {"robot"}
# Export into an existing dataset with no labels to apply, so the runtime
# uploads the export after the action exits and its staged files stay to read.
_RUNTIME_UPLOAD = {"upload_destination": "ds_existing", "output_tags": ""}


class _FakeDataset:
    """``roboto.Dataset`` stand-in that records the files, metadata and labels an export gives it."""

    def __init__(self, dataset_id: str, name: str | None = None, metadata: dict | None = None) -> None:
        self.dataset_id = dataset_id
        self.name = name
        self.metadata = dict(metadata or {})
        self.files: dict[str, bytes] = {}
        self.tags: list[str] = []
        self.custom_fields: dict[str, str] = {}
        self.calls: list[str] = []

    def upload_files(self, files, file_destination_paths, print_progress=True):
        self.calls.append("upload")
        self.files.update({file_destination_paths[p]: p.read_bytes() for p in files})

    def put_metadata(self, metadata):
        # Stores each key as given; a dot in a key is not a path.
        self.metadata.update(metadata)
        if "lerobot" in metadata:
            self.calls.append(f"status {metadata['lerobot']['export']['status']}")

    def update(self, metadata_changeset=None, custom_fields_changeset=None):
        if metadata_changeset is not None:
            self.metadata.update(metadata_changeset.put_fields or {})
        for name, value in (custom_fields_changeset.set_fields if custom_fields_changeset else {}).items():
            if name not in _ORG_CUSTOM_FIELDS:
                raise RobotoIllegalArgumentException(f"Custom field '{name}' is not defined or not Ready for dataset.")
            self.calls.append(f"custom_field {name}")
            self.custom_fields[name] = value

    def remove_tags(self, tags):
        self.tags = [t for t in self.tags if t not in tags]

    def put_tags(self, tags):
        self.calls.append("tags")
        self.tags = [*self.tags, *tags]


class _FileChangesets:
    """``FilesChangesetFileManager`` stand-in: the metadata stamped on each output file, by relative path."""

    def __init__(self) -> None:
        self.fields: dict[str, dict] = {}

    def put_fields(self, relative_path: str, metadata: dict) -> None:
        self.fields.setdefault(relative_path, {}).update(metadata)


class _Context:
    """``roboto.InvocationContext`` stand-in for an invocation that names no dataset.

    ``upload_destination`` is the id of the dataset the invocation uploads to,
    another kind of destination, or ``None`` when it names none.
    """

    log_level = 30
    org_id = "og_test"
    roboto_client = None

    def __init__(
        self, harness: _Harness, invocation_id: str, parameters: dict[str, str],
        upload_destination: str | InvocationUploadDestination | None, is_dry_run: bool,
    ) -> None:
        self.invocation_id = invocation_id
        self.input_dir = harness.tmp_path / invocation_id / "input"
        self.output_dir = harness.tmp_path / invocation_id / "output"
        # The runtime's own bookkeeping, which it puts in the output directory.
        (self.output_dir / ".metadata").mkdir(parents=True)
        (self.output_dir / ".metadata" / f"dataset_metadata_changeset_{invocation_id}.json").touch()
        self.org = SimpleNamespace(assets=harness.assets)
        self.is_dry_run = is_dry_run
        self.file_changeset_manager = _FileChangesets()
        if isinstance(upload_destination, str):
            upload_destination = InvocationUploadDestination.dataset(upload_destination)
        self.invocation = SimpleNamespace(upload_destination=upload_destination)
        self._parameters = {"collection_id": "cl_test", "contract": _CONTRACT_ASSET, **parameters}

    @property
    def staging(self) -> Path:
        """Where the export is staged, and what the runtime uploads to an existing dataset."""
        return self.output_dir / self.invocation_id

    @property
    def dataset(self):
        raise ActionRuntimeException("The invocation names no dataset")

    @property
    def dataset_id(self):
        raise AssertionError("the export must not read the invocation's dataset id")

    def get_parameter(self, name: str) -> str:
        return self._parameters[name]

    def get_optional_parameter(self, name: str, default_value: str | None = None) -> str | None:
        return self._parameters.get(name, default_value)


@pytest.fixture
def export(tmp_path, monkeypatch):
    """Return ``export(resource_type, sources, *, upload_destination, dry_run, **parameters)``.

    It runs ``main`` and returns its context. ``export.created`` lists the
    datasets ``main`` created, and ``export.existing`` maps the id of each
    dataset an invocation may name as its upload destination to its fake.
    ``export.session_devices`` maps a session's id to its devices' ids, and
    ``export.device_types`` a device's id to its device type's id; a session
    missing from the first has no device.
    """
    harness = _Harness(tmp_path, monkeypatch)
    contract_asset = harness.assets.root / _CONTRACT_ASSET
    contract_asset.parent.mkdir(parents=True)
    contract_asset.write_text(_CONTRACT)
    created: list[_FakeDataset] = []
    existing = {"ds_existing": _FakeDataset("ds_existing")}
    # ``main`` would redirect the test process's stderr and serialize the fake topics' records.
    monkeypatch.setattr(main_mod, "install_svt_stderr_filter", lambda: None)
    monkeypatch.setattr(main_mod, "topic_descriptors_from_topics", lambda topics: {})

    def create(name, metadata, caller_org_id, roboto_client):
        created.append(_FakeDataset(f"ds_new{len(created) + 1}", name, metadata))
        created[-1].calls.append(f"created with status {metadata['lerobot']['export']['status']}")
        return created[-1]

    monkeypatch.setattr(roboto.Dataset, "create", create)
    monkeypatch.setattr(roboto.Dataset, "from_id", lambda dataset_id, roboto_client: existing[dataset_id])
    session_devices: dict[str, list[str]] = {}
    device_types: dict[str, str | None] = {}
    fake_devices(monkeypatch, session_devices, device_types)

    def run(
        resource_type: roboto.CollectionResourceType,
        sources: list[EpisodeSource],
        *,
        upload_destination: str | InvocationUploadDestination | None = None,
        dry_run: bool = False,
        **parameters: str,
    ) -> _Context:
        collection = SimpleNamespace(
            record=SimpleNamespace(version=1, resource_type=resource_type, name=_COLLECTION_NAME),
        )
        # Read per run, so a test can write another contract to the org's assets before it exports.
        contract = load_contract(contract_asset)
        prepared = {s.scope_key: PreparedScope(contract, harness.topics, []) for s in sources}
        monkeypatch.setattr(roboto.Collection, "from_id", lambda collection_id: collection)
        monkeypatch.setattr(main_mod, "resolve_episode_sources", lambda *_: ResolvedSources(sources, prepared))
        harness.converted.append([])
        context = _Context(harness, f"iv_{len(harness.converted)}", parameters, upload_destination, dry_run)
        main_mod.main(context)
        return context

    run.harness = harness
    run.created = created
    run.existing = existing
    run.session_devices = session_devices
    run.device_types = device_types
    return run


def _event_sources(*indices: int) -> list[EpisodeSource]:
    return [
        EpisodeSource("event", event_id, _DS, (_DS,), start, end, {"task": task})
        for event_id, start, end, task in _events(*indices)
    ]


def _session_sources(*indices: int) -> list[EpisodeSource]:
    return [
        EpisodeSource("session", f"se_{i}", f"se_{i}", (_DS,), start, end, {"task": task})
        for i, (_, start, end, task) in zip(indices, _events(*indices), strict=True)
    ]


def _sessions_with_instruction(*instructions: str | None) -> list[EpisodeSource]:
    """Sessions without ``task`` metadata, whose custom field ``instruction`` holds each of ``instructions``."""
    return [
        replace(session, metadata={}, custom_fields={"instruction": instruction})
        for session, instruction in zip(_session_sources(*range(len(instructions))), instructions, strict=True)
    ]


def _lineage(out: Path) -> list[tuple]:
    episodes = json.loads((out / "combined" / "meta" / "roboto_lineage.json").read_text())["episodes"]
    return [(e["session_id"], e["event_id"], e["source_dataset_id"], e["cache_hit"]) for e in episodes]


@_v3_only
def test_session_collection_exports_through_the_cache_with_subtasks_and_session_lineage(export):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    # Arrange
    (_, start, end, task), (_, later_start, later_end, later_task) = _events(0, 1)
    grasp = SubtaskWindow("ev_grasp", "grasp", start + 2 * _SECOND // 10, start + 6 * _SECOND // 10)
    sessions = [
        EpisodeSource("session", "se_0", "se_0", (_DS,), start, end, {"task": task}, (grasp,)),
        EpisodeSource("session", "se_1", "se_1", (_DS,), later_start, later_end, {"task": later_task}),
    ]

    # Act
    export(roboto.CollectionResourceType.Session, sessions, **_RUNTIME_UPLOAD, episode_cache="true")
    out = export(
        roboto.CollectionResourceType.Session, sessions, **_RUNTIME_UPLOAD, episode_cache="true",
    ).staging

    # Assert
    assert export.harness.converted == [["se_0", "se_1"], []]
    assert _lineage(out) == [("se_0", None, _DS, True), ("se_1", None, _DS, True)]
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["collection_resource_type"] == "session"
    assert manifest["source_datasets"] == [_DS]
    assert [(e["session_id"], e["event_id"]) for e in manifest["episode_to_event"]] == [("se_0", None), ("se_1", None)]
    # The cached episodes hold no sub-tasks; the export labels them after the merge.
    assert manifest["subtasks"]["episodes"] == [{
        "episode_index": 0,
        "session_id": "se_0",
        "segments": [
            {"content": "no_subtask", "start_frame": 0, "event_id": None},
            {"content": "grasp", "start_frame": 2, "event_id": "ev_grasp"},
            {"content": "no_subtask", "start_frame": 6, "event_id": None},
        ],
    }]
    root = out / "combined"
    second_session = LeRobotDataset(root.name, root=root, episode_filter=lambda ep: ep["roboto/session_id"] == "se_1")
    assert second_session.episodes == [1]
    assert "language_persistent" in second_session.meta.features


@_v3_only
def test_subtasks_stay_on_their_frames_when_an_episode_drops_frames_at_its_start(export):
    # Arrange
    # The session starts 0.3 s before the recording has data. The joint state and action hold their
    # last value, and have none to hold on the first three reference frames, so the episode drops them.
    start = _T0 - 3 * _SECOND // 10
    grasp = SubtaskWindow("ev_grasp", "grasp", _T0 + 2 * _SECOND // 10, _T0 + 6 * _SECOND // 10)
    session = EpisodeSource("session", "se_0", "se_0", (_DS,), start, _T0 + _SECOND, {}, (grasp,))

    # Act
    out = export(
        roboto.CollectionResourceType.Session, [session], **_RUNTIME_UPLOAD, episode_cache="true",
    ).staging

    # Assert
    manifest = json.loads((out / "manifest.json").read_text())
    (episode,) = manifest["episode_to_event"]
    # 11 of the 14 reference frames from -0.3 s to 1.0 s are kept.
    assert (episode["dropped_frames"], episode["n_frames"]) == ([0, 1, 2], 11)
    # grasp covers reference frames 5 to 8, which are the episode's frames 2 to 5.
    assert manifest["subtasks"]["episodes"][0]["segments"] == [
        {"content": "no_subtask", "start_frame": 0, "event_id": None},
        {"content": "grasp", "start_frame": 2, "event_id": "ev_grasp"},
        {"content": "no_subtask", "start_frame": 6, "event_id": None},
    ]


@_v3_only
def test_event_collection_exports_with_event_ids_and_no_session_fields(export):
    # Arrange
    events = _event_sources(0, 1)

    # Act
    out = export(roboto.CollectionResourceType.Event, events, **_RUNTIME_UPLOAD).staging

    # Assert
    assert _lineage(out) == [(None, "ev_0", _DS, False), (None, "ev_1", _DS, False)]
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["collection_resource_type"] == "event"
    assert manifest["episodes_per_dataset"] == {_DS: 2}
    assert [e["event_id"] for e in manifest["episode_to_event"]] == ["ev_0", "ev_1"]
    assert all("session_id" not in e for e in manifest["episode_to_event"])
    assert manifest["subtasks"] is None


def test_export_without_upload_destination_fills_a_new_dataset_named_after_the_collection(export):
    """With only a collection and a contract, the LeRobot dataset fills the top of a new dataset."""
    # Arrange
    contract_bytes = (export.harness.assets.root / _CONTRACT_ASSET).read_bytes()

    # Act
    export(roboto.CollectionResourceType.Event, _event_sources(0, 1), episode_cache="true")

    # Assert
    (dataset,) = export.created
    assert dataset.name == f"LeRobot export of {_COLLECTION_NAME}"
    assert "meta/info.json" in dataset.files
    assert {path.split("/")[0] for path in dataset.files} == {"meta", "data", "videos", "roboto"}
    assert dataset.files["roboto/contract.yaml"] == contract_bytes
    manifest = json.loads(dataset.files["roboto/manifest.json"])
    assert manifest["contract"]["path"] == _CONTRACT_ASSET
    assert manifest["contract"]["sha256"] == hashlib.sha256(contract_bytes).hexdigest()
    assert manifest["total_episodes"] == 2


def test_new_dataset_records_the_export_and_a_repo_id_unique_to_it(export):
    """The new dataset's ``lerobot`` metadata names the export, and its ``repo_id`` ends with the dataset's id."""
    # Act
    context = export(
        roboto.CollectionResourceType.Event, _event_sources(0, 1), episode_cache="true",
        new_dataset_name="Arm v2: pick & place",
    )

    # Assert
    (dataset,) = export.created
    assert dataset.name == "Arm v2: pick & place"
    assert set(dataset.metadata) == {"lerobot"}
    assert dataset.metadata["lerobot"]["repo_id"] == "roboto/arm-v2-pick-place-ds_new1"
    export_metadata = dataset.metadata["lerobot"]["export"]
    assert export_metadata == {
        "invocation_id": context.invocation_id,
        "collection_id": "cl_test",
        "collection_version": 1,
        "collection_resource_type": "event",
        "contract_name": "cache_test",
        "contract_version": 1,
        "contract_sha256": hashlib.sha256(_CONTRACT.encode()).hexdigest(),
        "contract_path": _CONTRACT_ASSET,
        "total_episodes": 2,
        "total_frames": export_metadata["total_frames"],
        "task_fallback_count": 0,
        "lerobot_version": main_mod._pkg_version("lerobot"),
        "robot_type": "test_arm",
        "had_dedup": False,
        "dedup_groups": 0,
        "status": "complete",
    }
    assert export_metadata["total_frames"] > 0


def test_export_into_a_new_dataset_leaves_nothing_for_the_runtime_to_upload(export):
    """The output directory ends empty, the runtime's own files included, so no other dataset gets anything."""
    # Act
    context = export(roboto.CollectionResourceType.Event, _event_sources(0), episode_cache="true")

    # Assert
    assert list(context.output_dir.iterdir()) == []
    assert context.file_changeset_manager.fields == {}


def test_failed_conversion_creates_no_dataset(export, monkeypatch):
    """The new dataset is created only once the conversion has succeeded."""
    # Arrange
    def fail(*args, **kwargs):
        raise RuntimeError("conversion failed")

    monkeypatch.setattr(main_mod, "_write_lineage", fail)

    # Act
    with pytest.raises(RuntimeError, match="conversion failed"):
        export(roboto.CollectionResourceType.Event, _event_sources(0), episode_cache="true")

    # Assert
    assert export.created == []


def test_upload_destination_and_new_dataset_name_together_are_refused_before_converting(export):
    # Act
    with pytest.raises(ValueError, match=r"upload destination.*ds_existing.*new_dataset_name"):
        export(
            roboto.CollectionResourceType.Event, _event_sources(0), episode_cache="true",
            upload_destination="ds_existing", new_dataset_name="My export",
        )

    # Assert
    assert export.harness.converted == [[]]
    assert export.created == []
    assert export.existing["ds_existing"].calls == []


class _DisabledAssets:
    def get_file_by_path(self, relative_path):
        raise RobotoFeatureNotAvailableException("not available for this organization")


@pytest.mark.parametrize(
    ("parameters", "assets", "message"),
    [
        ({"contract": ""}, None, "The contract parameter is required"),
        ({"contract": "lerobot-contracts/missing.yaml"}, None, "No contract at 'lerobot-contracts/missing.yaml'"),
        ({}, _DisabledAssets(), "asset storage is not enabled for this org"),
    ],
    ids=["unset", "no-such-asset", "asset-storage-disabled"],
)
def test_contract_that_cannot_be_read_from_assets_fails_before_converting(
    export, monkeypatch, parameters, assets, message,
):
    """A missing contract parameter, asset, or asset storage fails the run before anything is converted."""
    # Arrange
    if assets is not None:
        monkeypatch.setattr(export.harness, "assets", assets)

    # Act
    with pytest.raises(ValueError, match=message):
        export(roboto.CollectionResourceType.Event, _event_sources(0), episode_cache="true", **parameters)

    # Assert
    assert export.harness.converted == [[]]
    assert export.created == []


def test_export_into_the_upload_destination_keeps_the_invocation_folder(export):
    """An existing dataset gets the export under ``<invocation id>/``, uploaded by the runtime after the action."""
    # Act
    context = export(
        roboto.CollectionResourceType.Event, _event_sources(0, 1), episode_cache="true",
        **_RUNTIME_UPLOAD,
    )

    # Assert
    iv = context.invocation_id
    assert export.created == []
    assert (context.staging / "combined" / "meta" / "info.json").is_file()
    assert (context.staging / "manifest.json").is_file()
    assert (context.staging / "contract.yaml").read_text() == _CONTRACT
    dataset = export.existing["ds_existing"]
    record = dataset.metadata[f"invocations.{iv}"]
    assert (record["contract_path"], record["total_episodes"]) == (_CONTRACT_ASSET, 2)
    stamps = context.file_changeset_manager.fields
    assert stamps[f"{iv}/combined/meta/info.json"]["lerobot"] == {"repo_id": f"ds_existing/{iv}"}
    assert stamps[f"{iv}/manifest.json"]["contract_path"] == _CONTRACT_ASSET
    assert "lerobot" not in stamps[f"{iv}/manifest.json"]
    assert "lerobot" not in dataset.metadata


def test_existing_and_new_datasets_record_the_same_facts_about_an_export(export):
    """An existing dataset's ``invocations.<invocation id>`` holds a new dataset's ``lerobot.export``.

    Less the invocation id, which is its key, and the status, which only a new dataset has.
    """
    # Act
    context = export(
        roboto.CollectionResourceType.Event, _event_sources(0, 1), episode_cache="true",
        upload_destination="ds_existing",
    )
    export(roboto.CollectionResourceType.Event, _event_sources(0, 1), episode_cache="true")

    # Assert
    record = export.existing["ds_existing"].metadata[f"invocations.{context.invocation_id}"]
    (dataset,) = export.created
    export_metadata = dataset.metadata["lerobot"]["export"]
    assert record == {k: v for k, v in export_metadata.items() if k not in ("invocation_id", "status")}


def test_sessions_on_devices_of_one_device_type_export_its_name_as_the_robot_type(export):
    """The dataset's ``robot_type`` is the device type's name, and the export records where it came from."""
    # Arrange
    export.session_devices.update({"se_0": ["robot_a"], "se_1": ["robot_b"]})
    export.device_types.update({"robot_a": "dt_arm", "robot_b": "dt_arm"})

    # Act
    export(roboto.CollectionResourceType.Session, _session_sources(0, 1), episode_cache="true")

    # Assert
    (dataset,) = export.created
    assert json.loads(dataset.files["meta/info.json"])["robot_type"] == "test_arm_v2"
    for path in ("meta/roboto_lineage.json", "roboto/manifest.json"):
        record = json.loads(dataset.files[path])
        assert (record["robot_type"], record["robot_type_source"]) == ("test_arm_v2", "device_type")
    assert dataset.metadata["lerobot"]["export"]["robot_type"] == "test_arm_v2"


def test_cached_episodes_of_another_robot_type_are_converted_again(export):
    # Arrange
    export.session_devices["se_0"] = ["robot_a"]
    export.device_types["robot_a"] = "dt_arm"
    sessions = _session_sources(0)
    export(roboto.CollectionResourceType.Session, sessions, **_RUNTIME_UPLOAD, episode_cache="true")

    # Act
    export.device_types["robot_a"] = "dt_gripper"
    out = export(
        roboto.CollectionResourceType.Session, sessions, **_RUNTIME_UPLOAD, episode_cache="true",
    ).staging

    # Assert
    assert export.harness.converted == [["se_0"], ["se_0"]]
    assert json.loads((out / "combined" / "meta" / "info.json").read_text())["robot_type"] == "test_gripper"


@pytest.mark.parametrize(
    ("upload_destination", "calls"),
    [
        (
            None,
            [
                "created with status uploading", "status uploading", "upload", "tags", "custom_field robot",
                "status complete",
            ],
        ),
        ("ds_existing", ["upload", "tags", "custom_field robot"]),
    ],
    ids=["new-dataset", "existing-dataset"],
)
def test_labels_are_applied_after_the_upload_and_an_undefined_custom_field_only_warns(
    export, caplog, upload_destination, calls,
):
    """A new dataset's export is marked complete only once its files are uploaded and its labels applied."""
    # Act
    with caplog.at_level("WARNING", logger="roboto_to_lerobot"):
        context = export(
            roboto.CollectionResourceType.Event, _event_sources(0), episode_cache="true",
            upload_destination=upload_destination,
            output_tags="lerobot_complete", output_custom_fields="robot=arm_v2, not_defined=x",
        )

    # Assert
    dataset = export.created[0] if upload_destination is None else export.existing[upload_destination]
    assert dataset.calls == calls
    assert (dataset.tags, dataset.custom_fields) == (["lerobot_complete"], {"robot": "arm_v2"})
    assert not context.staging.exists()
    assert [r.getMessage().split(":")[0] for r in caplog.records if "Custom field" in r.getMessage()] == [
        f"Custom field not_defined='x' not set on dataset {dataset.dataset_id}"
    ]


@pytest.mark.parametrize("upload_destination", [None, "ds_existing"], ids=["new-dataset", "existing-dataset"])
@pytest.mark.parametrize(
    ("parameters", "tags"), [({}, ["lerobot", "derived"]), ({"output_tags": ""}, [])], ids=["unset", "empty"],
)
def test_output_dataset_is_tagged_lerobot_and_derived_unless_output_tags_is_set(
    export, upload_destination, parameters, tags,
):
    # Act
    export(
        roboto.CollectionResourceType.Event, _event_sources(0), episode_cache="true",
        upload_destination=upload_destination, **parameters,
    )

    # Assert
    dataset = export.created[0] if upload_destination is None else export.existing[upload_destination]
    assert dataset.tags == tags


def test_dry_run_creates_no_dataset_and_applies_no_labels(export):
    """As with ``output_tags``, a dry run leaves the export in the output directory and changes nothing in Roboto."""
    # Act
    context = export(
        roboto.CollectionResourceType.Event, _event_sources(0), episode_cache="true", dry_run=True,
        output_tags="lerobot_complete", output_custom_fields="robot=arm_v2",
    )

    # Assert
    assert export.created == []
    assert (context.staging / "combined" / "meta" / "info.json").is_file()
    assert (context.staging / "roboto" / "manifest.json").is_file()


def test_interrupted_upload_leaves_the_new_dataset_uploading_and_unlabelled(export, monkeypatch):
    # Arrange
    def fail(self, files, file_destination_paths, print_progress=True):
        raise ConnectionError("upload interrupted")

    monkeypatch.setattr(_FakeDataset, "upload_files", fail)

    # Act
    with pytest.raises(ConnectionError):
        export(
            roboto.CollectionResourceType.Event, _event_sources(0), episode_cache="true",
            output_tags="lerobot_complete", output_custom_fields="robot=arm_v2",
        )

    # Assert
    (dataset,) = export.created
    assert dataset.metadata["lerobot"]["export"]["status"] == "uploading"
    assert (dataset.tags, dataset.custom_fields) == ([], {})


def test_dry_run_leaves_the_upload_destination_untouched(export):
    # Act
    context = export(
        roboto.CollectionResourceType.Event, _event_sources(0), episode_cache="true", dry_run=True,
        upload_destination="ds_existing", output_custom_fields="robot=arm_v2",
    )

    # Assert
    dataset = export.existing["ds_existing"]
    # Not even the default tags.
    assert (dataset.metadata, dataset.tags, dataset.custom_fields, dataset.files) == ({}, [], {}, {})
    # The runtime would apply file stamps to the dataset after the action exits.
    assert context.file_changeset_manager.fields == {}


@pytest.mark.parametrize(
    ("new_dataset_name", "message"),
    [("x" * 121, "at most 120 characters"), ("", "set but blank"), ("   ", "set but blank")],
    ids=["too-long", "empty", "whitespace"],
)
def test_new_dataset_name_too_long_or_blank_is_refused_before_converting(export, new_dataset_name, message):
    # Act
    with pytest.raises(ValueError, match=message):
        export(
            roboto.CollectionResourceType.Event, _event_sources(0), episode_cache="true",
            new_dataset_name=new_dataset_name,
        )

    # Assert
    assert export.harness.converted == [[]]
    assert export.created == []


def test_upload_destination_that_is_not_a_dataset_counts_as_none(export):
    """The runtime uploads only to a dataset, so another kind of destination exports into a new dataset."""
    # Arrange
    destination = InvocationUploadDestination(destination_type=UploadDestinationType.Unknown, destination_id="xx_1")

    # Act
    export(
        roboto.CollectionResourceType.Event, _event_sources(0), episode_cache="true",
        upload_destination=destination, new_dataset_name="My export",
    )

    # Assert
    assert [dataset.name for dataset in export.created] == ["My export"]


def _fail_to_label(*_args, **_kwargs):
    raise RuntimeError("labelling the dataset failed")


@pytest.mark.parametrize(
    ("label", "outcome"),
    [
        pytest.param(main_mod.label_dataset, nullcontext(), id="succeeds"),
        pytest.param(
            _fail_to_label, pytest.raises(RuntimeError, match="labelling the dataset failed"),
            id="fails-after-uploading",
        ),
    ],
)
def test_no_spool_file_is_uploaded_or_left_behind_by_an_export(export, monkeypatch, label, outcome):
    """The episodes' spool files are scratch space: never uploaded, and gone once the run ends."""
    # Arrange
    # A worker killed mid-episode leaves its spool file behind; the first event's spool file, kept, stands in for it.
    monkeypatch.setattr(main_mod.SpoolWriter, "discard", main_mod.SpoolWriter.close)
    # The new dataset is labelled after its files are uploaded, so a failure there leaves an uploaded export.
    monkeypatch.setattr(main_mod, "label_dataset", label)

    # Act
    with outcome:
        export(roboto.CollectionResourceType.Event, _event_sources(0, 1), episode_cache="true")

    # Assert
    (dataset,) = export.created
    assert "meta/info.json" in dataset.files
    assert [path for path in dataset.files if path.endswith(".spool") or "_spool" in path.split("/")] == []
    left = [p for p in export.harness.tmp_path.glob("iv_*/**/*") if p.suffix == ".spool" or p.name == "_spool"]
    assert left == []


def _extend_contract(export, yaml: str) -> None:
    """Add ``yaml`` to the contract the next export reads from the org's assets."""
    (export.harness.assets.root / _CONTRACT_ASSET).write_text(_CONTRACT + yaml)


_LABELLED_BY_CUSTOM_FIELD = """\
labels:
  task:
    from: ["session_custom_field:instruction"]
    on_missing: error
"""


def test_contract_that_names_a_custom_field_labels_each_episode_with_its_value(export):
    # Arrange
    _extend_contract(export, _LABELLED_BY_CUSTOM_FIELD)
    sessions = _sessions_with_instruction("wipe the table", "stack the cups")

    # Act
    out = export(
        roboto.CollectionResourceType.Session, sessions, **_RUNTIME_UPLOAD, episode_cache="true",
    ).staging

    # Assert
    manifest = json.loads((out / "manifest.json").read_text())
    assert [e["task"] for e in manifest["episode_to_event"]] == ["wipe the table", "stack the cups"]
    assert manifest["task_fallback_count"] == 0


def test_session_without_a_label_fails_the_export_before_converting_when_the_contract_requires_one(export):
    # Arrange
    _extend_contract(export, _LABELLED_BY_CUSTOM_FIELD)
    sessions = _sessions_with_instruction("wipe the table", None)

    # Act
    with pytest.raises(ValueError, match=r"1 of 2 episode.*se_1"):
        export(roboto.CollectionResourceType.Session, sessions, episode_cache="true")

    # Assert
    assert export.harness.converted == [[]]
    assert export.created == []


def test_episode_that_the_task_topic_leaves_unlabelled_fails_an_export_that_requires_a_label(export):
    """When the contract reads a task topic, a label is known to be missing only once the episode's data is read.

    The export fails then too, instead of skipping that episode and exporting the others.
    """
    # Arrange
    # The recording has no /task topic, so the topic labels no episode.
    _extend_contract(
        export,
        "tasks:\n  - {key: task, topic: /task, type: std_msgs/msg/String}\n"
        "labels: {task: {on_missing: error}}\n",
    )
    labelled, unlabelled = _session_sources(0, 1)
    sessions = [labelled, replace(unlabelled, metadata={})]

    # Act
    with pytest.raises(ValueError, match=r"se_1.*on_missing is 'error'"):
        export(roboto.CollectionResourceType.Session, sessions, episode_cache="true")

    # Assert
    assert export.created == []


def test_topic_that_pauses_fails_an_export_whose_pre_filter_needs_its_rate(export):
    """The export fails and names the episode, the stream and the remedy, instead of reporting success without the
    episode."""
    # Arrange: the joint states pause for 0.4 s, in the second session only.
    filtered = "    align: {method: hold, tolerance_ms: 200}\n"
    contract = export.harness.assets.root / _CONTRACT_ASSET
    contract.write_text(_CONTRACT.replace(
        filtered, filtered + "    transforms: [{type: butterworth_lowpass, stage: pre, cutoff_hz: 5}]\n",
    ))
    (joints,) = export.harness.topics["/joints"]
    since_start_s = (joints.df.index.asi8 - _T0) / _SECOND
    joints.df = joints.df[(since_start_s < 2.0) | (since_start_s >= 2.4)]

    # Act
    with pytest.raises(ValueError, match=r"se_1.*observation\.state.*fs_hz"):
        export(roboto.CollectionResourceType.Session, _session_sources(0, 1), episode_cache="true")

    # Assert
    assert export.created == []


@pytest.mark.parametrize(
    ("labels", "label", "reported"),
    [("", "default", True), ("labels: {task: {fallback: unlabelled}}\n", "unlabelled", False)],
    ids=["fallback-not-declared", "fallback-declared"],
)
def test_export_counts_unlabelled_episodes_and_reports_them_unless_the_contract_accepts_the_fallback(
    export, caplog, labels, label, reported,
):
    """Unlabelled episodes export with the fallback label, and an ERROR line reports them unless the contract sets it."""
    # Arrange
    _extend_contract(export, labels)
    sessions = _sessions_with_instruction(None, None)

    # Act
    out = export(
        roboto.CollectionResourceType.Session, sessions, **_RUNTIME_UPLOAD, episode_cache="true",
    ).staging

    # Assert
    manifest = json.loads((out / "manifest.json").read_text())
    assert [e["task"] for e in manifest["episode_to_event"]] == [label, label]
    assert manifest["task_fallback_count"] == 2
    lineage = json.loads((out / "combined" / "meta" / "roboto_lineage.json").read_text())
    assert lineage["task_fallback_count"] == 2
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert any(f"2 of 2 episode(s) are labelled {label!r}" in message for message in errors) == reported


@_v3_only
@pytest.mark.parametrize(
    ("events", "labelled"), [("lift", False), ("grasp", True)], ids=["selects-another-event", "selects-the-event"],
)
def test_only_the_events_the_contract_selects_become_subtasks(export, events, labelled):
    # Arrange
    _extend_contract(export, f"labels: {{subtasks: {{events: {events}}}}}\n")
    (_, start, end, task), = _events(0)
    grasp = SubtaskWindow("ev_grasp", "grasp", start + 2 * _SECOND // 10, start + 6 * _SECOND // 10)
    session = EpisodeSource("session", "se_0", "se_0", (_DS,), start, end, {"task": task}, (grasp,))

    # Act
    out = export(
        roboto.CollectionResourceType.Session, [session], **_RUNTIME_UPLOAD, episode_cache="true",
    ).staging

    # Assert
    # ``subtasks`` is null when no episode got a sub-task.
    assert (json.loads((out / "manifest.json").read_text())["subtasks"] is not None) == labelled


def test_removed_subtask_events_parameter_is_refused_before_converting(export):
    """An invocation that passes it would otherwise get every event as a sub-task, not only the events it names."""
    # Act
    with pytest.raises(ValueError, match=r"labels\.subtasks\.events"):
        export(
            roboto.CollectionResourceType.Session, _session_sources(0), episode_cache="true",
            subtask_events="grasp",
        )

    # Assert
    assert export.harness.converted == [[]]
    assert export.created == []
