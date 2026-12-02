"""Where an export goes, and how it gets there.

An export lands either in a new dataset, which the action creates once the
conversion has succeeded and then uploads the export to, or in the existing
dataset the invocation names as its upload destination, under
``<invocation id>/``. The runtime uploads the output directory only after
the action exits, too late for the action to label the dataset afterwards.
A trigger on ``dataset.tag_added`` needs every file in place when it fires,
so whenever the export is labelled the action uploads its files first.
"""

from __future__ import annotations

import pathlib
import re
import shutil
from dataclasses import dataclass
from typing import Any

import roboto
from roboto.exceptions import RobotoIllegalArgumentException, RobotoNotFoundException
from roboto.updates import CustomFieldChangeset

from .logger import logger

# Roboto refuses a dataset name longer than this.
DATASET_NAME_MAX_LENGTH = 120
# The LeRobot dataset's top folder in the staging folder: the converter
# writes it there, whichever dataset it goes to.
LEROBOT_ROOT = "combined"
# In a new dataset, the folder beside the LeRobot dataset that holds the
# export's manifest and archived contract.
RECORDS_FOLDER = "roboto"
# Values of a new dataset's ``lerobot.export.status``: the export is
# ``complete`` once its files are uploaded and its labels applied, so a
# dataset left ``uploading`` holds an interrupted export.
EXPORT_UPLOADING = "uploading"
EXPORT_COMPLETE = "complete"
# The output dataset's tags when ``output_tags`` is unset: it holds a LeRobot
# dataset, made from other data in Roboto rather than recorded. action.json
# declares the same default, which Roboto applies before the action starts.
DEFAULT_OUTPUT_TAGS = "lerobot,derived"


@dataclass(frozen=True)
class OutputDestination:
    """The dataset an export goes to.

    Exactly one of ``dataset`` (an existing dataset, which gets the export
    under ``<invocation_id>/``) and ``new_dataset_name`` (the name of the
    dataset to create, whose top the export fills) is set.
    """

    invocation_id: str
    dataset: roboto.Dataset | None = None
    new_dataset_name: str | None = None

    def records_dir(self, staging: pathlib.Path) -> pathlib.Path:
        """Folder of the staging folder for the manifest and the archived contract."""
        return staging if self.dataset is not None else staging / RECORDS_FOLDER

    def dataset_path(self, relative: pathlib.PurePath) -> str:
        """Path in the dataset of the staged file at ``relative`` in the staging folder."""
        if self.dataset is not None:
            return f"{self.invocation_id}/{relative.as_posix()}"
        if relative.parts[0] == LEROBOT_ROOT:
            relative = relative.relative_to(LEROBOT_ROOT)
        return relative.as_posix()


def parse_tags(raw: object) -> list[str]:
    """Split a comma-separated parameter value into its non-blank tags."""
    return [tag.strip() for tag in str(raw or "").split(",") if tag.strip()]


def parse_custom_fields(raw: object) -> dict[str, str]:
    """Read the ``output_custom_fields`` parameter: comma-separated ``name=value`` pairs.

    Split like ``output_tags``: on every comma, ignoring blank entries. Each
    entry splits at its first ``=``, and the name and value are stripped of
    surrounding whitespace, so a value may contain ``=`` but not a comma.
    Every value is text. A name given twice keeps its last value.

    Raises:
        ValueError: An entry has no ``=``, or a blank name or value.
    """
    fields: dict[str, str] = {}
    for entry in parse_tags(raw):
        name, sep, value = (part.strip() for part in entry.partition("="))
        if not (sep and name and value):
            raise ValueError(f"output_custom_fields entries must be name=value, got {entry!r}")
        fields[name] = value
    return fields


def repo_id(dataset_name: str, dataset_id: str) -> str:
    """LeRobot repo id of the export that fills a new dataset: ``roboto/<slug of its name>-<its id>``.

    The dataset id is in the last segment, so the segment differs between
    two exports even when their datasets have the same name.
    """
    slug = re.sub(r"[^a-z0-9]+", "-", dataset_name.lower()).strip("-")
    return f"roboto/{slug}-{dataset_id}" if slug else f"roboto/{dataset_id}"


def resolve_output_destination(
    context: roboto.InvocationContext, *, new_dataset_name: str | None, collection_name: str,
) -> OutputDestination:
    """Decide the dataset the export goes to, before any conversion.

    The destination is the invocation's upload destination when it names a
    dataset; otherwise a new dataset, named ``new_dataset_name`` or, when
    that is unset (``None``), after the collection, cut to Roboto's length
    limit. An upload destination that names no dataset counts as none, as
    it does for the runtime, which uploads only to a dataset. A local run
    has no invocation record, and so no upload destination.

    Raises:
        ValueError: ``new_dataset_name`` is blank or longer than Roboto
            allows, or both it and the upload destination are set.
    """
    if new_dataset_name is not None:
        new_dataset_name = new_dataset_name.strip()
        if not new_dataset_name:
            raise ValueError(
                "new_dataset_name is set but blank. Leave it unset to name the new dataset after the collection."
            )
    try:
        upload_destination = context.invocation.upload_destination
    except RobotoNotFoundException:
        upload_destination = None
    existing_id = upload_destination.destination_id if upload_destination and upload_destination.is_dataset else None

    if existing_id is not None:
        if new_dataset_name:
            raise ValueError(
                f"The invocation's upload destination (dataset {existing_id}) and the new_dataset_name parameter "
                f"({new_dataset_name!r}) are both set. Set the upload destination to export into that dataset, "
                "or new_dataset_name to export into a new dataset, not both."
            )
        dataset = roboto.Dataset.from_id(existing_id, roboto_client=context.roboto_client)
        return OutputDestination(context.invocation_id, dataset=dataset)

    name = new_dataset_name or f"LeRobot export of {collection_name}"[:DATASET_NAME_MAX_LENGTH].strip()
    if len(name) > DATASET_NAME_MAX_LENGTH:
        raise ValueError(f"new_dataset_name must be at most {DATASET_NAME_MAX_LENGTH} characters, got {len(name)}")
    return OutputDestination(context.invocation_id, new_dataset_name=name)


def create_output_dataset(
    context: roboto.InvocationContext, name: str, export_metadata: dict[str, Any],
) -> roboto.Dataset:
    """Create the new dataset, its export ``uploading``, then give it its repo id (see ``set_export_metadata``)."""
    dataset = roboto.Dataset.create(
        name=name,
        metadata={"lerobot": {"export": {**export_metadata, "status": EXPORT_UPLOADING}}},
        caller_org_id=context.org_id,
        roboto_client=context.roboto_client,
    )
    set_export_metadata(dataset, export_metadata, EXPORT_UPLOADING)
    logger.info("Created dataset %s (%r) for the export.", dataset.dataset_id, name)
    return dataset


def set_export_metadata(dataset: roboto.Dataset, export_metadata: dict[str, Any], status: str) -> None:
    """Set the new dataset's ``lerobot`` metadata: ``repo_id``, and ``export_metadata`` with ``status`` as ``export``.

    The whole ``lerobot`` object is written at once, so the keys nest
    however Roboto treats dots in a metadata key.
    """
    dataset.put_metadata({"lerobot": {
        "repo_id": repo_id(dataset.name, dataset.dataset_id),
        "export": {**export_metadata, "status": status},
    }})


def upload_staged_output(dataset: roboto.Dataset, staging: pathlib.Path, destination: OutputDestination) -> None:
    """Upload every file under ``staging`` to ``dataset`` at ``destination.dataset_path``, then remove ``staging``.

    Removing it leaves the runtime nothing of the export to upload after the action exits.
    """
    files = [path for path in staging.rglob("*") if path.is_file()]
    dataset.upload_files(
        files,
        file_destination_paths={path: destination.dataset_path(path.relative_to(staging)) for path in files},
        print_progress=False,
    )
    shutil.rmtree(staging)
    logger.info("Uploaded %d file(s) to dataset %s.", len(files), dataset.dataset_id)


def clear_output_dir(output_dir: pathlib.Path) -> None:
    """Remove everything in ``output_dir``, the runtime's own files under ``.metadata/`` included.

    When the invocation names no upload destination but names input data in
    one dataset, the runtime uploads whatever the output directory holds to
    that dataset, and reads its input manifest under ``.metadata/`` to find
    it. An export into a new dataset uploads itself, so nothing may remain.
    """
    for child in output_dir.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()


def label_dataset(dataset: roboto.Dataset, tags: list[str], custom_fields: dict[str, str]) -> None:
    """Apply ``tags`` and then ``custom_fields`` to ``dataset``, once its files are uploaded.

    A tag the dataset already has is removed first, since adding it again
    would otherwise publish no ``dataset.tag_added`` event. Each custom field
    is set on its own, so a field the org has not defined, or a value it
    rejects, costs only that field: it is logged as a warning.
    """
    if tags:
        already_tagged = [tag for tag in tags if tag in dataset.tags]
        if already_tagged:
            dataset.remove_tags(already_tagged)
        dataset.put_tags(tags)
        logger.info("Tagged dataset %s %s.", dataset.dataset_id, tags)
    for name, value in custom_fields.items():
        try:
            dataset.update(custom_fields_changeset=CustomFieldChangeset(set_fields={name: value}))
        except RobotoIllegalArgumentException as e:
            logger.warning("Custom field %s=%r not set on dataset %s: %s", name, value, dataset.dataset_id, e)
        else:
            logger.info("Set custom field %s=%r on dataset %s.", name, value, dataset.dataset_id)
