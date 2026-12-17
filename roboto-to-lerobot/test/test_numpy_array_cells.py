"""The decoders read the cells SDK 0.70 returns: numpy arrays, and integers of the recorded width.

Until 0.69, ``get_data_as_df`` gave MCAP topics' array fields as lists or
``array.array`` and their integers as int64.
"""

from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest
from roboto_to_lerobot.extract import flatten_joint_state, flatten_nested_array
from roboto_to_lerobot.runtime.decoders import (
    _dec_joint_state,
    _dec_joint_trajectory,
    _dec_multidof_command,
    _dec_raw_image,
)

SEC = 1_700_000_000
NS = SEC * 1_000_000_000


def _spec(names=()):
    return SimpleNamespace(selector={"names": list(names)}, topic="/t", key="k", image=None)


def _frame(**columns) -> pd.DataFrame:
    """One message, its header stamp typed as the message schema types it."""
    data = {
        "header.stamp.sec": np.array([SEC], dtype=np.int32),
        "header.stamp.nanosec": np.array([5], dtype=np.uint32),
    }
    for name, value in columns.items():
        cell = np.empty(1, dtype=object)
        cell[0] = value
        data[name] = cell
    return pd.DataFrame(data)


def _points(*points) -> np.ndarray:
    cells = np.empty(len(points), dtype=object)
    cells[:] = points
    return cells


POINT = {"positions": np.array([1.0, 2.0]), "time_from_start": {"sec": 1, "nanosec": 7}}


@pytest.mark.parametrize("position", [[1.0, 2.0], []])
def test_joint_state_without_selector_returns_every_position(position):
    row = _frame(name=np.array(["a", "b"], dtype=object), position=np.array(position)).iloc[0]

    assert _dec_joint_state(row, _spec()).tolist() == position


@pytest.mark.parametrize("values", [[1.0, 2.0], []])
def test_multidof_command_without_selector_returns_values_then_their_derivatives(values):
    row = _frame(
        values=np.array(values), values_dot=np.array(values), dof_names=np.array(["a", "b"], dtype=object)
    ).iloc[0]

    assert _dec_multidof_command(row, _spec()).tolist() == values * 2


def test_joint_trajectory_points_are_timed_from_the_header_stamp():
    row = _frame(joint_names=np.array(["a", "b"], dtype=object), points=_points(POINT, POINT)).iloc[0]

    decoded = _dec_joint_trajectory(row, _spec(["b"]))

    assert decoded["timestamps"] == [NS + 5 + 1_000_000_007] * 2
    assert [v.tolist() for v in decoded["values"]] == [[2.0], [2.0]]


def test_joint_trajectory_without_points_decodes_to_no_rows():
    row = _frame(joint_names=np.array(["a"], dtype=object), points=_points()).iloc[0]

    assert _dec_joint_trajectory(row, _spec())["values"] == []


def test_flatten_joint_state_keeps_the_header_stamp():
    df = _frame(name=np.array(["a"], dtype=object), position=np.array([1.5]))

    assert flatten_joint_state(df).to_dict("records") == [{"timestamp": NS + 5, "position.a": 1.5}]


def test_flatten_nested_array_skips_messages_without_elements():
    df = pd.concat([_frame(points=_points(POINT, POINT)[:1]), _frame(points=_points())])

    rows = flatten_nested_array(
        df, array_field="points", values_field="positions", timestamp_field="time_from_start"
    )

    assert rows["timestamp"].tolist() == [NS + 5 + 1_000_000_007]


@pytest.mark.parametrize(
    ("encoding", "compressed"),
    [("rgb8", False), ("16UC1", True), ("mono8", True)],
)
def test_raw_image_reads_pixels_and_png_previews(encoding, compressed):
    pixels = np.full((4, 6, 3), 90, dtype=np.uint8)
    data = np.frombuffer(
        cv2.imencode(".png", pixels[..., 0])[1].tobytes() if compressed else pixels.tobytes(), dtype=np.uint8
    )
    msg = pd.Series({"encoding": encoding, "height": 4, "width": 6, "data": data})

    assert np.array_equal(_dec_raw_image(msg, _spec()), pixels)


@pytest.mark.parametrize(
    ("encoding", "depth", "data", "expected"),
    [
        pytest.param("mono8", None, b"\xff\xd8\xff" * 8, np.tile([255, 216, 255], 8).reshape(4, 6, 1), id="jpeg-mono8"),
        pytest.param(
            "rgb8", None, b"\x89PNG\r\n\x1a\n" + bytes(64),
            np.frombuffer(b"\x89PNG\r\n\x1a\n" + bytes(64), dtype=np.uint8).reshape(4, 6, 3), id="png-rgb8",
        ),
        # 0xD8FF mm is 55.551 m, 216/255 of the way through the range.
        pytest.param("16UC1", {"range": [0.0, 65.535]}, b"\xff\xd8" * 24, np.full((4, 6, 1), 216), id="jpeg-depth"),
    ],
)
def test_raw_image_whose_pixels_begin_with_a_file_signature_is_read_as_pixels(encoding, depth, data, expected):
    msg = pd.Series({"encoding": encoding, "height": 4, "width": 6, "data": np.frombuffer(data, dtype=np.uint8)})
    spec = SimpleNamespace(topic="/t", key="k", image={"depth": depth})

    assert np.array_equal(_dec_raw_image(msg, spec), np.broadcast_to(expected, (4, 6, 3)))
