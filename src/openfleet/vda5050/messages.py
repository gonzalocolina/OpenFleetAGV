"""VDA 5050 v3.0.0 message builders, topic helpers and JSON-schema validation.

The official JSON schemas (MIT, © VDA) are vendored in `schemas/`. Every message
built here is valid against them (enforced by tests), so any third-party fleet
manager or robot speaking VDA 5050 v3 can interoperate with OpenFleetAGV.
"""

from __future__ import annotations

import itertools
import json
from datetime import UTC, datetime, timedelta
from functools import cache
from importlib import resources
from typing import Any

from jsonschema import Draft202012Validator

VERSION = "3.0.0"
MAJOR = "v3"
INTERFACE = "uagv"
MANUFACTURER = "OpenFleet"

SUBTOPICS = (
    "order",
    "instantActions",
    "state",
    "visualization",
    "connection",
    "factsheet",
    "zoneSet",
    "responses",
)
_SCHEMA_FILE = {
    "order": "order.schema",
    "instantActions": "instantActions.schema",
    "state": "state.schema",
    "visualization": "visualization.schema",
    "connection": "connection.schema",
    "factsheet": "factsheet.schema",
    "zoneSet": "zoneSet.schema",
    "responses": "responses.schema",
}

# Simulation epoch: timestamps are derived from the simulation clock so runs are reproducible.
EPOCH = datetime(2026, 1, 1, 6, 0, 0, tzinfo=UTC)


def topic(serial: str, subtopic: str, manufacturer: str = MANUFACTURER) -> str:
    return f"{INTERFACE}/{MAJOR}/{manufacturer}/{serial}/{subtopic}"


def parse_topic(t: str) -> tuple[str, str, str]:
    """Return (manufacturer, serial, subtopic)."""
    parts = t.split("/")
    return parts[2], parts[3], parts[4]


def timestamp(sim_time: float | None = None) -> str:
    dt = EPOCH + timedelta(seconds=sim_time) if sim_time is not None else datetime.now(UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


class HeaderFactory:
    """headerId is defined per topic and incremented by 1 with each sent message."""

    def __init__(self, serial: str, manufacturer: str = MANUFACTURER) -> None:
        self.serial, self.manufacturer = serial, manufacturer
        self._counters: dict[str, itertools.count] = {}

    def __call__(self, subtopic: str, sim_time: float | None = None) -> dict[str, Any]:
        c = self._counters.setdefault(subtopic, itertools.count())
        return {
            "headerId": next(c),
            "timestamp": timestamp(sim_time),
            "version": VERSION,
            "manufacturer": self.manufacturer,
            "serialNumber": self.serial,
        }


# ---------------------------------------------------------------------- order
def action(
    action_type: str,
    action_id: str,
    blocking: str = "HARD",
    params: dict[str, Any] | None = None,
    desc: str = "",
) -> dict[str, Any]:
    a: dict[str, Any] = {"actionType": action_type, "actionId": action_id, "blockingType": blocking}
    if desc:
        a["actionDescriptor"] = desc
    if params:
        a["actionParameters"] = [{"key": k, "value": v} for k, v in params.items()]
    return a


def action_params(a: dict[str, Any]) -> dict[str, Any]:
    return {p["key"]: p["value"] for p in a.get("actionParameters", [])}


def node(
    node_id: str,
    seq: int,
    released: bool,
    x: float,
    y: float,
    map_id: str,
    theta: float | None = None,
    actions: list[dict] | None = None,
    deviation: float = 0.3,
) -> dict[str, Any]:
    pos: dict[str, Any] = {"x": round(x, 4), "y": round(y, 4), "mapId": map_id}
    if theta is not None:
        pos["theta"] = max(-3.14159, min(3.14159, round(float(theta), 5)))
    pos["allowedDeviationXY"] = {"a": deviation, "b": deviation, "theta": 0.0}
    return {
        "nodeId": node_id,
        "sequenceId": seq,
        "released": released,
        "nodePosition": pos,
        "actions": actions or [],
    }


def edge(
    edge_id: str,
    seq: int,
    released: bool,
    max_speed: float | None = None,
    corridor: float | None = None,
    length: float | None = None,
    actions: list[dict] | None = None,
) -> dict[str, Any]:
    e: dict[str, Any] = {"edgeId": edge_id, "sequenceId": seq, "released": released, "actions": actions or []}
    if max_speed is not None:
        e["maximumSpeed"] = round(max_speed, 3)
    if length is not None:
        e["length"] = round(length, 3)
    if corridor is not None:
        e["corridor"] = {
            "leftWidth": corridor,
            "rightWidth": corridor,
            "corridorReferencePoint": "KINEMATIC_CENTER",
        }
    return e


def order(
    header: dict, order_id: str, update_id: int, nodes: list[dict], edges: list[dict], desc: str = ""
) -> dict:
    msg = {**header, "orderId": order_id, "orderUpdateId": update_id, "nodes": nodes, "edges": edges}
    if desc:
        msg["orderDescription"] = desc
    return msg


def instant_actions(header: dict, actions: list[dict]) -> dict:
    for a in actions:
        a["blockingType"] = "NONE"  # mandatory for instant actions in v3
    return {**header, "actions": actions}


def connection(header: dict, state: str) -> dict:
    return {**header, "connectionState": state}


# ---------------------------------------------------------------------- validation
@cache
def _validator(subtopic: str) -> Draft202012Validator:
    text = resources.files("openfleet.vda5050.schemas").joinpath(_SCHEMA_FILE[subtopic]).read_text()
    schema = json.loads(text)
    # The schemas use `definitions` with JSON-pointer refs. Resolving a `$ref` costs more than
    # checking what it points to, so the (non-recursive) refs are inlined once here. Annotation
    # keywords beside a `$ref` are dropped so the target is substituted directly: they do not
    # change validation, and wrapping them in `allOf` would move every error path.
    return Draft202012Validator(_inline_refs(schema, schema.get("definitions", {})))


# Draft 2020-12 ignores these for validation. A sibling that does constrain the instance
# (for example `type` or `properties`) is kept and applied with allOf.
_REF_ANNOTATIONS = frozenset({"description", "title", "examples", "default", "$comment", "deprecated"})


def _inline_refs(node: Any, defs: dict[str, Any], seen: tuple[str, ...] = ()) -> Any:
    if isinstance(node, list):
        return [_inline_refs(x, defs, seen) for x in node]
    if not isinstance(node, dict):
        return node
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/definitions/") and ref.count("/") == 2:
        name = ref.rsplit("/", 1)[1]
        if name in defs and name not in seen:  # a recursive ref stays a ref
            target = _inline_refs(defs[name], defs, (*seen, name))
            rest = {
                k: _inline_refs(v, defs, seen)
                for k, v in node.items()
                if k != "$ref" and k not in _REF_ANNOTATIONS
            }
            return {"allOf": [target], **rest} if rest else target
    return {k: v if k == "definitions" else _inline_refs(v, defs, seen) for k, v in node.items()}


def validate(subtopic: str, msg: dict) -> list[str]:
    """Return a list of human-readable schema violations (empty = valid)."""
    return [
        f"{'/'.join(map(str, e.absolute_path))}: {e.message}" for e in _validator(subtopic).iter_errors(msg)
    ]
