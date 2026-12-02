"""Tests for the ``robot_type`` an export writes: the episodes' device type when they share one, else the contract's."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
import roboto
from roboto.exceptions import RobotoNotFoundException, RobotoUnauthorizedException
from roboto_to_lerobot.episode_sources import EpisodeSource
from roboto_to_lerobot.robot_type import RobotType, resolve_robot_type

_ORG = "og_test"
_TYPE_NAMES = {"dt_arm": "test_arm_v2", "dt_gripper": "test_gripper"}


def fake_devices(
    monkeypatch: pytest.MonkeyPatch,
    sessions: dict[str, list[str] | Exception],
    device_types: dict[str, str | None],
) -> list[str]:
    """Serve each session's device ids, each device's device type id, and ``_TYPE_NAMES``.

    A session missing from ``sessions`` has no devices; a session mapped to
    an exception fails its lookup with it. Returns the ids of the sessions
    looked up, which grows as they are.
    """
    looked_up: list[str] = []

    def session_from_id(session_id, roboto_client=None):
        looked_up.append(session_id)
        devices = sessions.get(session_id, [])
        if isinstance(devices, Exception):
            raise devices
        return SimpleNamespace(list_devices=lambda: iter(devices))

    def device_from_id(device_id, roboto_client=None, org_id=None):
        assert org_id == _ORG
        return SimpleNamespace(device_type_id=device_types[device_id])

    def device_type_from_id(device_type_id, roboto_client=None, org_id=None):
        assert org_id == _ORG
        return SimpleNamespace(name=_TYPE_NAMES[device_type_id])

    monkeypatch.setattr(roboto.Session, "from_id", session_from_id)
    monkeypatch.setattr(roboto.Device, "from_id", device_from_id)
    monkeypatch.setattr(roboto.DeviceType, "from_id", device_type_from_id)
    return looked_up


def _sessions(*session_ids: str) -> list[EpisodeSource]:
    return [EpisodeSource("session", sid, sid, ("ds_test",), 0, 1) for sid in session_ids]


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_episodes_whose_devices_share_a_device_type_get_its_name(monkeypatch, caplog):
    # Arrange
    fake_devices(monkeypatch, {"se_0": ["robot_a"], "se_1": ["robot_b"]}, {"robot_a": "dt_arm", "robot_b": "dt_arm"})

    # Act
    robot_type = resolve_robot_type(_sessions("se_0", "se_1"), "test_arm", _ORG)

    # Assert
    assert robot_type == RobotType("test_arm_v2", "device_type")
    assert _warnings(caplog) == []


@pytest.mark.parametrize(
    ("sessions", "device_types", "warning"),
    [
        pytest.param(
            {"se_0": ["robot_a"], "se_1": ["robot_b"]}, {"robot_a": "dt_arm", "robot_b": "dt_gripper"},
            "'test_arm_v2', 'test_gripper', which differ", id="types-differ",
        ),
        pytest.param(
            {"se_0": ["robot_a"]}, {"robot_a": "dt_arm"},
            "'test_arm_v2', but 1 of 2 episode(s) have no device type", id="one-session-without-a-device",
        ),
        pytest.param({"se_0": ["robot_a"], "se_1": ["robot_a"]}, {"robot_a": None}, None, id="untyped-device"),
        pytest.param(
            {"se_0": ["robot_a", "robot_b"], "se_1": ["robot_a", "robot_b"]},
            {"robot_a": "dt_arm", "robot_b": "dt_arm"},
            None, id="several-devices",
        ),
    ],
)
def test_episodes_without_one_shared_device_type_get_the_contracts_robot_type(
    monkeypatch, caplog, sessions, device_types, warning,
):
    # Arrange
    fake_devices(monkeypatch, sessions, device_types)

    # Act
    robot_type = resolve_robot_type(_sessions("se_0", "se_1"), "test_arm", _ORG)

    # Assert
    assert robot_type == RobotType("test_arm", "contract")
    expected = [f"Episode devices have device type(s) {warning}; using the contract's robot_type 'test_arm'."]
    assert _warnings(caplog) == (expected if warning else [])


def test_no_device_type_and_no_contract_robot_type_gives_unknown(monkeypatch):
    fake_devices(monkeypatch, {}, {})

    assert resolve_robot_type(_sessions("se_0"), None, _ORG) == RobotType("unknown", "unknown")


def test_failed_lookups_count_as_no_device_with_one_warning(monkeypatch, caplog):
    # Arrange
    fake_devices(
        monkeypatch,
        {"se_0": RobotoNotFoundException("no session se_0"), "se_1": RobotoUnauthorizedException("not permitted")},
        {},
    )

    # Act
    robot_type = resolve_robot_type(_sessions("se_0", "se_1"), "test_arm", _ORG)

    # Assert
    assert robot_type == RobotType("test_arm", "contract")
    (warning,) = _warnings(caplog)
    assert "se_0: no session se_0; se_1: not permitted" in warning


def test_event_episodes_get_the_contracts_robot_type_without_a_lookup(monkeypatch):
    # Arrange
    looked_up = fake_devices(monkeypatch, {}, {})
    events = [EpisodeSource("event", "ev_0", "ds_test", ("ds_test",), 0, 1)]

    # Act
    robot_type = resolve_robot_type(events, "test_arm", _ORG)

    # Assert
    assert robot_type == RobotType("test_arm", "contract")
    assert looked_up == []
