"""Choose the ``robot_type`` the LeRobot dataset records.

Roboto knows an episode's robot type when the episode comes from a session
with exactly one device, and that device has a device type. When every
episode's device has the same device type, the export records that type's
name. Otherwise it records the contract's ``robot_type``, or ``unknown``
when the contract sets none.

An episode of an event collection comes from a dataset event, which belongs
to no session, so it has no device here.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, NamedTuple

import roboto

from .episode_sources import EpisodeSource
from .logger import logger

UNKNOWN_ROBOT_TYPE = "unknown"
_LOOKUP_THREADS = 16


class RobotType(NamedTuple):
    """The ``robot_type`` to write, and where it came from."""

    name: str
    source: Literal["device_type", "contract", "unknown"]


def resolve_robot_type(
    sources: Sequence[EpisodeSource], contract_robot_type: str | None, org_id: str,
) -> RobotType:
    """Choose the ``robot_type`` for an export of ``sources``.

    Looks up the device of each distinct source session, then the name of
    each device type found, in parallel. A lookup that fails, for any
    reason, counts as the session having no device type: it is logged in
    one warning and never fails the export.
    """
    session_ids = sorted({s.source_id for s in sources if s.source_type == "session"})
    event_count = sum(s.source_type != "session" for s in sources)
    if event_count:
        logger.info(
            "%d of %d episode(s) come from dataset events, which belong to no session or device.",
            event_count, len(sources),
        )
    type_ids, failed = _lookup_all(lambda sid: _session_device_type_id(sid, org_id), session_ids)
    type_names, failed_types = _lookup_all(
        lambda tid: roboto.DeviceType.from_id(tid, org_id=org_id).name,
        sorted({tid for tid in type_ids.values() if tid}),
    )
    failed += failed_types
    if failed:
        logger.warning(
            "Could not look up %d session device(s) or device type(s); those episodes count as having no "
            "device type: %s",
            len(failed), "; ".join(failed),
        )

    # Only sessions were looked up, so an event's episode has no entry and gets ``None``.
    names = [type_names.get(type_ids.get(s.source_id)) for s in sources]
    found = sorted({n for n in names if n is not None})
    if len(found) == 1 and None not in names:
        logger.info("robot_type %r: the device type of every episode's device.", found[0])
        return RobotType(found[0], "device_type")

    fallback = (
        RobotType(contract_robot_type, "contract") if contract_robot_type
        else RobotType(UNKNOWN_ROBOT_TYPE, "unknown")
    )
    if found:
        reason = (
            "which differ" if len(found) > 1
            else f"but {names.count(None)} of {len(names)} episode(s) have no device type"
        )
        logger.warning(
            "Episode devices have device type(s) %s, %s; using %s.",
            ", ".join(map(repr, found)), reason,
            f"the contract's robot_type {fallback.name!r}" if fallback.source == "contract"
            else "robot_type 'unknown', as the contract sets none",
        )
    return fallback


def _session_device_type_id(session_id: str, org_id: str) -> str | None:
    """The device type id of the session's device; ``None`` when it has no device, several, or an untyped one."""
    device_ids = list(roboto.Session.from_id(session_id).list_devices())
    if len(device_ids) != 1:
        return None
    return roboto.Device.from_id(device_ids[0], org_id=org_id).device_type_id


def _lookup_all(lookup: Callable[[str], Any], keys: list[str]) -> tuple[dict[str, Any], list[str]]:
    """Run ``lookup`` on every key in parallel; return the results by key, and one line per failed key."""
    if not keys:
        return {}, []

    def attempt(key: str) -> Any:
        try:
            return lookup(key)
        except Exception as exc:  # A failed lookup, whatever its cause, must not fail the export.
            return exc

    results: dict[str, Any] = {}
    failed: list[str] = []
    with ThreadPoolExecutor(min(_LOOKUP_THREADS, len(keys))) as pool:
        for key, value in zip(keys, pool.map(attempt, keys), strict=True):
            if isinstance(value, Exception):
                failed.append(f"{key}: {value}")
            else:
                results[key] = value
    return results, failed
