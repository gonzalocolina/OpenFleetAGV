"""Message transport used by robots and the fleet manager.

Two interchangeable implementations with the same semantics:

* `InProcessBus` — deterministic, single-process, used by tests and benchmarks
  (whole shifts simulated faster than real time). It can also emulate a real
  network on the simulation clock (`NetworkModel`): per-message latency and
  jitter, QoS 0 loss, and clients that drop off and come back (last will,
  retained messages re-delivered on reconnect). Delivery order per client is
  preserved, as over one TCP connection; the randomness is seeded.
* `MqttBus` — real MQTT 3.1.1 (paho-mqtt) against any broker (the bundled amqtt
  broker, mosquitto, EMQX, HiveMQ...). Each robot opens its own connection with a
  VDA 5050 last-will `connection` message (CONNECTION_BROKEN).

Incoming messages are queued and delivered by `flush()` on the caller's thread,
so robot/fleet logic never runs concurrently with itself.
"""

from __future__ import annotations

import functools
import json
import math
import queue
import random
import threading
import uuid
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

Handler = Callable[[str, Any], None]


@functools.lru_cache(maxsize=65536)
def topic_matches(pattern: str, topic: str) -> bool:
    """MQTT topic filter match (memoised: every publish is checked against every subscription)."""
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


@dataclass
class NetworkModel:
    """What the network does to messages, on the simulation clock.

    latency/jitter: one-way delay = latency + U(0, jitter) seconds, never reordering
    messages to the same client. loss: probability that a non-retained message to one
    subscriber is lost (QoS 0), only on topics matching `lossy_topics`."""

    latency: float = 0.0
    jitter: float = 0.0
    loss: float = 0.0
    lossy_topics: tuple[str, ...] = ("uagv/#",)
    seed: int = 0

    @property
    def ideal(self) -> bool:
        return self.latency == 0.0 and self.jitter == 0.0 and self.loss == 0.0


class InProcessBus:
    """A tiny broker shared by all clients of one process. `client()` returns per-client views.

    With a `NetworkModel` and a `clock` (simulation time), messages are delivered by
    `flush()` only once their delivery time has come; without, delivery is immediate."""

    def __init__(self, network: NetworkModel | None = None, clock: Callable[[], float] | None = None) -> None:
        self._subs: list[tuple[str, Handler, InProcessClient]] = []
        self._retained: dict[str, bytes] = {}
        self._immediate: list[tuple[str, Handler]] = []
        self.taps: list[Callable[[str, Any], None]] = []
        self.network = network or NetworkModel()
        self.clock = clock or (lambda: 0.0)
        self._rng = random.Random(self.network.seed)
        self.clients: dict[str, InProcessClient] = {}
        self.lost = 0

    def add_immediate(self, pattern: str, handler: Handler) -> None:
        """Handler runs inside `call()` and its return value is the response."""
        self._immediate.append((pattern, handler))

    def client(self, name: str = "", will: tuple[str, Any] | None = None) -> InProcessClient:
        c = InProcessClient(self, name, will)
        if name:
            self.clients[name] = c
        return c

    def _deliver_at(self, cl: InProcessClient) -> float:
        net = self.network
        if net.ideal:
            return -math.inf
        at = self.clock() + net.latency + (self._rng.uniform(0.0, net.jitter) if net.jitter else 0.0)
        at = max(at, cl._last_at)  # one connection: no reordering
        cl._last_at = at
        return at

    def _route(self, topic: str, raw: bytes, retain: bool, sender: InProcessClient | None = None) -> None:
        if sender is not None and not sender.online:
            return  # published while disconnected: gone
        if retain:
            self._retained[topic] = raw
        for tap in self.taps:
            tap(topic, raw)
        net = self.network
        lossy = net.loss > 0 and not retain and any(topic_matches(p, topic) for p in net.lossy_topics)
        for pattern, handler, cl in self._subs:
            if not cl.online or not topic_matches(pattern, topic):
                continue
            if lossy and self._rng.random() < net.loss:
                self.lost += 1
                continue
            cl._inbox.append((self._deliver_at(cl), topic, raw, handler))

    def disconnect(self, name: str) -> None:
        """The client's connection drops: the broker publishes its last will, and messages to and
        from it are lost until `reconnect`."""
        cl = self.clients[name]
        if not cl.online:
            return
        cl.online = False
        cl._inbox.clear()
        if cl.will is not None:
            self._route(cl.will[0], _encode(cl.will[1]), retain=True)

    def reconnect(self, name: str) -> None:
        """The client is back: subscriptions are restored (retained messages delivered again) and
        its on-connect callbacks run, as with a real MQTT client."""
        cl = self.clients[name]
        if cl.online:
            return
        cl.online = True
        for pattern, handler, c in self._subs:
            if c is cl:
                for t, raw in self._retained.items():
                    if topic_matches(pattern, t):
                        cl._inbox.append((self._deliver_at(cl), t, raw, handler))
        for cb in cl._on_connect:
            cb()


class InProcessClient:
    def __init__(self, bus: InProcessBus, name: str, will: tuple[str, Any] | None = None) -> None:
        self.bus, self.name, self.will = bus, name, will
        self._inbox: deque[tuple[float, str, bytes, Handler]] = deque()
        self._last_at = -math.inf
        self._on_connect: list[Callable[[], None]] = []
        self.online = True

    def on_connect(self, callback: Callable[[], None]) -> None:
        """Run `callback` after every reconnection (not the first connection)."""
        self._on_connect.append(callback)

    def publish(self, topic: str, payload: Any, retain: bool = False, qos: int = 0) -> None:
        self.bus._route(topic, _encode(payload), retain, sender=self)

    def subscribe(self, pattern: str, handler: Handler) -> None:
        self.bus._subs.append((pattern, handler, self))
        for t, raw in self.bus._retained.items():
            if topic_matches(pattern, t):
                self._inbox.append((self.bus._deliver_at(self), t, raw, handler))

    def flush(self, max_messages: int = 10_000) -> int:
        n = 0
        now = self.bus.clock()
        while self._inbox and n < max_messages and self._inbox[0][0] <= now:
            _, t, raw, h = self._inbox.popleft()
            h(t, _decode(raw))
            n += 1
        return n

    def call(self, topic: str, payload: Any, timeout: float = 2.0) -> Any:
        for pattern, handler in self.bus._immediate:
            if topic_matches(pattern, topic):
                return handler(topic, payload)
        raise TimeoutError(topic)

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
        self._immediate: list[tuple[str, Handler]] = []
        self._immediate_lock = threading.Lock()
        self._on_connect_cbs: list[Callable[[], None]] = []
        self._ever_connected = False
        self._reconnected = threading.Event()
        self._connected = threading.Event()
        self._c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id, protocol=mqtt.MQTTv311)
        if will:
            self._c.will_set(will[0], _encode(will[1]), qos=1, retain=True)
        self._c.on_connect = self._on_connect
        self._c.on_message = self._on_message
        self._c.reconnect_delay_set(0.5, 5)
        self._c.connect_async(host, port, keepalive=15)
        self._c.loop_start()
        if not self._connected.wait(connect_timeout):
            raise ConnectionError(f"MQTT broker not reachable at {host}:{port}")

    def _on_connect(self, client, userdata, flags, reason_code, properties=None) -> None:
        with self._immediate_lock:
            imm = [p for p, _ in self._immediate]
        patterns = list(self._handlers) + imm
        for pattern in patterns:
            client.subscribe(pattern, qos=0)
        if self._ever_connected:
            self._reconnected.set()  # callbacks run on the owner's thread, in flush()
        self._ever_connected = True
        self._connected.set()

    def on_connect(self, callback: Callable[[], None]) -> None:
        """Run `callback` (on the thread calling `flush`) after every reconnection. The broker has
        published the last will meanwhile, so a robot uses this to announce itself ONLINE again."""
        self._on_connect_cbs.append(callback)

    def _on_message(self, client, userdata, message) -> None:
        with self._immediate_lock:
            immediate = list(self._immediate)
        for pattern, handler in immediate:
            if topic_matches(pattern, message.topic):
                handler(message.topic, _decode(message.payload))
                return
        self._inbox.put((message.topic, message.payload))

    def add_immediate(self, pattern: str, handler: Handler) -> None:
        """Handler runs on the MQTT thread. Used for hardware request/response."""
        with self._immediate_lock:
            self._immediate.append((pattern, handler))
        if self._connected.is_set():
            self._c.subscribe(pattern, qos=0)

    def call(self, topic: str, payload: Any, timeout: float = 5.0) -> Any:
        """Publish `payload` (a dict) and block until the reply arrives.

        The payload gains a `reply` topic. The peer publishes the response there;
        that message is delivered on the MQTT thread, not via `flush()`, so this
        is safe to call from a thread that is itself inside `flush()`.
        """
        reply = f"{topic}/reply/{uuid.uuid4().hex}"
        box: dict[str, Any] = {}
        done = threading.Event()

        def on_reply(t: str, msg: Any) -> None:
            box["msg"] = msg
            done.set()

        body = dict(payload)
        body["reply"] = reply
        self.add_immediate(reply, on_reply)
        try:
            self.publish(topic, body)
            if not done.wait(timeout):
                raise TimeoutError(topic)
            return box["msg"]
        finally:
            with self._immediate_lock:
                self._immediate = [(p, h) for p, h in self._immediate if h is not on_reply]
            if self._connected.is_set():
                self._c.unsubscribe(reply)

    def publish(self, topic: str, payload: Any, retain: bool = False, qos: int = 0) -> None:
        self._c.publish(topic, _encode(payload), qos=qos, retain=retain)

    def subscribe(self, pattern: str, handler: Handler) -> None:
        self._handlers[pattern].append(handler)
        self._c.subscribe(pattern, qos=0)

    def flush(self, max_messages: int = 10_000) -> int:
        n = 0
        if self._reconnected.is_set():
            self._reconnected.clear()
            for cb in self._on_connect_cbs:
                cb()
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
