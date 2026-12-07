"""Every VDA 5050 message exchanged during a simulated shift must be valid against the official v3 schemas."""

from collections import Counter

from openfleet.sim.headless import build, run
from openfleet.vda5050 import messages as vda
from openfleet.vda5050.bus import _decode, topic_matches


def test_topic_helpers():
    t = vda.topic("AMR-01", "order")
    assert t == "uagv/v3/OpenFleet/AMR-01/order"
    assert vda.parse_topic(t) == ("OpenFleet", "AMR-01", "order")
    assert topic_matches("uagv/v3/+/+/state", "uagv/v3/OpenFleet/AMR-01/state")
    assert not topic_matches("uagv/v3/+/+/state", "uagv/v3/OpenFleet/AMR-01/order")
    assert topic_matches("openfleet/#", "openfleet/v1/AMR-01/telemetry")


def test_builders_are_schema_valid():
    for sub in vda._SCHEMA_FILE:
        vda._validator(sub)  # every inlined official schema still loads
    h = vda.HeaderFactory("AMR-01")
    n0 = vda.node("A", 0, True, 1.0, 2.0, "hall_1", theta=3.14159265)
    n1 = vda.node(
        "B", 2, False, 3.0, 2.0, "hall_1", actions=[vda.action("pick", "a1", "HARD", {"loadId": "P1"})]
    )
    e = vda.edge("A--B", 1, False, max_speed=0.6, corridor=0.5, length=2.0)
    assert vda.validate("order", vda.order(h("order"), "o1", 0, [n0, n1], [e])) == []
    ia = vda.instant_actions(h("instantActions"), [vda.action("startPause", "i1")])
    assert vda.validate("instantActions", ia) == []
    assert vda.validate("connection", vda.connection(h("connection"), "ONLINE")) == []
    assert h("order")["headerId"] == 1  # per-topic counters


def test_invalid_order_is_reported():
    errs = vda.validate("order", {"orderId": "x"})
    assert errs
    assert all("allOf" not in e for e in errs)


def test_annotation_beside_a_ref_does_not_wrap_allof():
    # VDA schemas put "description" next to some $refs. That must not become allOf,
    # or every error path under the ref gains an allOf/0 segment.
    defs = {"box": {"type": "object", "required": ["n"], "properties": {"n": {"type": "integer"}}}}
    schema = {
        "type": "object",
        "properties": {"item": {"$ref": "#/definitions/box", "description": "a box"}},
        "definitions": defs,
    }
    out = vda._inline_refs(schema, defs)
    assert out["properties"]["item"] == defs["box"]
    errs = vda.Draft202012Validator(out).iter_errors({"item": {}})
    paths = ["/".join(map(str, e.absolute_path)) for e in errs]
    assert paths and all("allOf" not in p for p in paths)


def test_all_messages_in_a_shift_are_valid():
    runner, fm, bus = build(dispatcher="baseline", seed=11, n_humans=4, n_forklifts=1)
    seen: Counter = Counter()
    errors: list[str] = []

    def tap(topic: str, raw: bytes) -> None:
        if not topic.startswith("uagv/"):
            return
        sub = topic.split("/")[-1]
        seen[sub] += 1
        errs = vda.validate(sub, _decode(raw))
        if errs:
            errors.append(f"{topic}: {errs[0]}")

    for topic, raw in list(bus._retained.items()):  # connection + factsheet are retained, sent at start-up
        tap(topic, raw)
    bus.taps.append(tap)
    run(runner, fm, 90.0)
    assert not errors, errors[:5]
    for sub in ("order", "state", "visualization", "connection", "factsheet"):
        assert seen[sub] > 0, f"no {sub} message exchanged"


def test_mqtt_bus_call_unsubscribes_reply_topic():
    import threading

    import pytest

    from openfleet.vda5050.bus import MqttBus

    subscribed: list[str] = []
    unsubscribed: list[str] = []

    class FakeClient:
        def subscribe(self, topic, qos=0):
            subscribed.append(topic)

        def unsubscribe(self, topic):
            unsubscribed.append(topic)

        def publish(self, topic, payload, qos=0, retain=False):
            pass

    bus = MqttBus.__new__(MqttBus)
    bus._c = FakeClient()
    bus._immediate = []
    bus._immediate_lock = threading.Lock()
    bus._connected = threading.Event()
    bus._connected.set()

    with pytest.raises(TimeoutError):
        bus.call("openfleet/hw/v1/AMR-01/rpc", {"method": "lift"}, timeout=0.01)

    assert len(subscribed) == 1
    assert unsubscribed == subscribed
    assert bus._immediate == []
