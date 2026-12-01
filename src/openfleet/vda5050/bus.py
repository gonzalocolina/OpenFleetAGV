"""Message transport used by robots and the fleet manager.

Two interchangeable implementations with the same semantics:

* `InProcessBus` — deterministic, single-process, used by tests and benchmarks
  (whole shifts simulated faster than real time).
* `MqttBus` — real MQTT 3.1.1 (paho-mqtt) against any broker (the bundled amqtt
  broker, mosquitto, EMQX, HiveMQ...). Each robot opens its own connection with a
  VDA 5050 last-will `connection` message (CONNECTION_BROKEN).

Incoming messages are queued and delivered by `flush()` on the caller's thread,
so robot/fleet logic never runs concurrently with itself.
"""

from __future__ import annotations

import json
import queue
import threading
from collections import defaultdict
from collections.abc import Callable
from typing import Any

Handler = Callable[[str, Any], None]


def topic_matches(pattern: str, topic: str) -> bool:
    p, t = pattern.split("/"), topic.split("/")
    for i, part in enumerate(p):
        if part == "#":
            return True
        if i >= len(t) or (part != "+" and part != t[i]):
            return False
    return len(p) == len(t)


def _encode(payload: Any) -> bytes:
    return (
        payload
        if isinstance(payload, bytes | bytearray)
        else json.dumps(payload, separators=(",", ":")).encode()
    )


def _decode(raw: bytes) -> Any:
    try:
        return json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return bytes(raw)


class InProcessBus:
    """A tiny broker shared by all clients of one process. `client()` returns per-client views."""

    def __init__(self) -> None:
        self._subs: list[tuple[str, Handler, InProcessClient]] = []
        self._retained: dict[str, bytes] = {}
        self.taps: list[Callable[[str, Any], None]] = []

    def client(self, name: str = "", will: tuple[str, Any] | None = None) -> InProcessClient:
        return InProcessClient(self, name)

    def _route(self, topic: str, raw: bytes, retain: bool) -> None:
        if retain:
            self._retained[topic] = raw
        for tap in self.taps:
            tap(topic, raw)
        for pattern, handler, cl in self._subs:
            if topic_matches(pattern, topic):
                cl._inbox.append((topic, raw, handler))


class InProcessClient:
    def __init__(self, bus: InProcessBus, name: str) -> None:
        self.bus, self.name = bus, name
        self._inbox: list[tuple[str, bytes, Handler]] = []

    def publish(self, topic: str, payload: Any, retain: bool = False, qos: int = 0) -> None:
        self.bus._route(topic, _encode(payload), retain)

    def subscribe(self, pattern: str, handler: Handler) -> None:
        self.bus._subs.append((pattern, handler, self))
        for t, raw in self.bus._retained.items():
            if topic_matches(pattern, t):
                self._inbox.append((t, raw, handler))

    def flush(self, max_messages: int = 10_000) -> int:
        n = 0
        while self._inbox and n < max_messages:
            t, raw, h = self._inbox.pop(0)
            h(t, _decode(raw))
            n += 1
        return n

    def close(self) -> None:
        self.bus._subs = [s for s in self.bus._subs if s[2] is not self]


class MqttBus:
    """paho-mqtt client with a thread-safe inbox drained by `flush()`."""

    def __init__(
        self,
        client_id: str,
        host: str = "127.0.0.1",
        port: int = 1883,
        will: tuple[str, Any] | None = None,
        connect_timeout: float = 10.0,
    ) -> None:
        import paho.mqtt.client as mqtt

        self._inbox: queue.SimpleQueue[tuple[str, bytes]] = queue.SimpleQueue()
        self._handlers: dict[str, list[Handler]] = defaultdict(list)
        self._connected = threading.Event()
        self._c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id, protocol=mqtt.MQTTv311)
        if will:
            self._c.will_set(will[0], _encode(will[1]), qos=1, retain=True)
        self._c.on_connect = self._on_connect
        self._c.on_message = lambda c, u, m: self._inbox.put((m.topic, m.payload))
        self._c.reconnect_delay_set(0.5, 5)
        self._c.connect_async(host, port, keepalive=15)
        self._c.loop_start()
        if not self._connected.wait(connect_timeout):
            raise ConnectionError(f"MQTT broker not reachable at {host}:{port}")

    def _on_connect(self, client, userdata, flags, reason_code, properties=None) -> None:
        for pattern in self._handlers:
            client.subscribe(pattern, qos=0)
        self._connected.set()

    def publish(self, topic: str, payload: Any, retain: bool = False, qos: int = 0) -> None:
        self._c.publish(topic, _encode(payload), qos=qos, retain=retain)

    def subscribe(self, pattern: str, handler: Handler) -> None:
        self._handlers[pattern].append(handler)
        self._c.subscribe(pattern, qos=0)

    def flush(self, max_messages: int = 10_000) -> int:
        n = 0
        while n < max_messages:
            try:
                t, raw = self._inbox.get_nowait()
            except queue.Empty:
                break
            payload = _decode(raw)
            for pattern, hs in list(self._handlers.items()):
                if topic_matches(pattern, t):
                    for h in hs:
                        h(t, payload)
            n += 1
        return n

    def close(self) -> None:
        self._c.loop_stop()
        self._c.disconnect()
