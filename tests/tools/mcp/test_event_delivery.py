"""Delivery selection, SEP-3415 routing, admission ordering and stream recovery."""
import asyncio
from contextlib import aclosing
from types import SimpleNamespace

import pytest
from mcp.shared.inbound import encode_header_value
from tools.mcp import event_delivery as delivery, events
from tools.mcp.event_wire import EventWire, NAMED


def test_mode_choice():
    assert events.choose_mode(["poll", "push", "webhook"], None, "https://callback") == "webhook"
    assert events.choose_mode(["poll", "push", "webhook"], None, None) == "push"
    assert events.choose_mode(["poll", "push"], "poll", None) == "poll"
    with pytest.raises(ValueError):
        events.choose_mode(["poll"], "push", None)


def test_headers_on_all_named_methods_only():
    name = " event "
    session = SimpleNamespace(_stamp=lambda data, opts: None, _intercept_notification=lambda *args: False)
    wire = EventWire(session)
    schema = {"type": "object", "properties": {"tenant": {"type": "string", "x-mcp-header": "Tenant"}}}
    good = {"name": name, "inputSchema": schema}
    bad = {"name": "bad", "inputSchema": {"type": "object", "x-mcp-header": "Bad Header"}}
    assert list(wire.validated_types([bad, good])) == [good]
    wire.types[name] = good
    wire.configure_headers()
    for method in NAMED:
        opts = {}
        session._stamp({"method": method, "params": {"name": name, "arguments": {"tenant": " b "}}}, opts)
        assert {k.lower(): v for k, v in opts["headers"].items()} == {
            "mcp-name": encode_header_value(name), "mcp-param-tenant": encode_header_value(" b ")}
    opts = {}
    session._stamp({"method": "events/list", "params": {}}, opts)
    assert not opts


@pytest.mark.asyncio
async def test_stream_watchdog_cancels_request_and_reconnect_uses_new_id():
    ids, cancelled = [], []

    async def raw(method, params, opts):
        key = opts["request_id"]
        ids.append(key)
        assert "timeout" not in opts and method == "events/stream"
        meta = {"io.modelcontextprotocol/subscriptionId": key}
        try:
            wire.intercept("notifications/events/active", {"heartbeatMs": 5, "_meta": meta})
            await asyncio.Future()
        finally:
            cancelled.append(key)

    session = SimpleNamespace(_intercept_notification=lambda *args: False, _stamp=lambda *args: None,
                              _dispatcher=SimpleNamespace(send_raw_request=raw))
    wire = EventWire(session)
    for cursor in (None, "resume"):
        async with aclosing(wire.stream({"name": "x", "cursor": cursor})) as frames:
            assert (await anext(frames))[0] == "active"
            with pytest.raises(TimeoutError):
                await anext(frames)
    assert len(set(ids)) == 2 and cancelled == ids and not wire.streams


@pytest.mark.asyncio
async def test_poll_retries_local_admission_and_drains_backlog(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    route = {"mcp_event": {"server": "server", "name": "x", "arguments": {}, "mode": "poll"}}
    events._write_route("route", route)
    server = SimpleNamespace(session=object(), _config={"event_poll_floor_ms": 1234})
    requests, sleeps, attempts = [], [], []
    replies = [{"events": [], "cursor": None}, {"events": [], "cursor": "start", "hasMore": True},
               {"events": [{"eventId": "one"}], "cursor": "after"},
               {"events": [{"eventId": "one"}], "cursor": "after", "nextPollMs": 2345}]
    async def send(session, method, params):
        requests.append(params.copy())
        if not replies:
            raise asyncio.CancelledError()
        return replies.pop(0)
    async def admit(*args):
        attempts.append(events._load_state()["route"]["cursor"])
        if len(attempts) == 1:
            raise RuntimeError("admission unavailable")
    async def sleep(delay):
        sleeps.append(delay)
    monkeypatch.setattr(events, "_send", send)
    monkeypatch.setattr(delivery, "admit", admit)
    monkeypatch.setattr(delivery.asyncio, "sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        await delivery._read(server, "route", route)
    assert [req["cursor"] for req in requests] == [None, None, "start", "after", "after"]
    assert "maxAgeMs" not in requests[3]
    assert attempts == ["start", "start"] and events._load_state()["route"]["cursor"] == "after"
    assert sleeps == [1.234, 0, 1, 1.234, 2.345]


@pytest.mark.asyncio
async def test_push_reconnects_from_admitted_cursor_then_terminates(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    requests, admitted = [], []
    route = {"mcp_event": {"server": "server", "name": "x", "arguments": {}, "mode": "push"}}
    events._write_route("route", route)
    async def stream(params):
        requests.append(params)
        yield "active", {"cursor": params["cursor"]}
        if len(requests) == 1:
            yield "event", {"eventId": "one", "cursor": "c1"}
            yield "error", {"error": {"message": "transient"}}
            yield "heartbeat", {"cursor": "c2"}
            raise ConnectionError("closed")
        yield "terminated", {"error": {"code": -32023}}
    async def admit(name, route, payload):
        admitted.append(payload["eventId"])
    async def sleep(delay):
        pass
    server = SimpleNamespace(session=SimpleNamespace(hermes_events=SimpleNamespace(types={"x": {}}, stream=stream)),
                             _config={})
    monkeypatch.setattr(delivery, "admit", admit)
    monkeypatch.setattr(delivery.asyncio, "sleep", sleep)
    await delivery._read(server, "route", route)
    assert admitted == ["one"]
    assert requests[1]["cursor"] == "c2" and requests[1]["maxAgeMs"] > 0
    assert not events._load_routes("server")


@pytest.mark.asyncio
async def test_header_mismatch_refreshes_descriptors_and_retries_once():
    from mcp.shared.exceptions import MCPError
    calls = []
    async def send(request, _result_type):
        calls.append(request.method)
        if request.method == "events/list":
            return {"events": [{"name": "x", "delivery": ["poll"]}]}
        raise MCPError(-32020, "HeaderMismatch")
    session = SimpleNamespace(send_request=send, _intercept_notification=lambda *_: False)
    wire = EventWire(session)
    wire.types["x"] = {}
    with pytest.raises(MCPError):
        await events._send(session, "events/poll", {"name": "x", "arguments": {}})
    assert calls == ["events/poll", "events/list", "events/poll"]


@pytest.mark.parametrize(("version", "extensions", "expected"), [
    ("2025-11-25", {events.EXTENSION: {}}, False),
    ("2026-07-28", {}, False),
    ("2026-07-28", {events.EXTENSION: {}}, True),
])
def test_negotiation_requires_both_version_and_extension(version, extensions, expected):
    server = SimpleNamespace(session=SimpleNamespace(protocol_version=version),
                             initialize_result=SimpleNamespace(capabilities=SimpleNamespace(extensions=extensions)))
    assert events.events_available(server) == expected


@pytest.mark.asyncio
async def test_overflow_never_delivers_a_frame_past_a_dropped_event():
    async def raw(method, params, opts):
        meta = {"io.modelcontextprotocol/subscriptionId": opts["request_id"]}
        wire.intercept("notifications/events/active", {"_meta": meta, "heartbeatMs": 1000})
        for i in range(260):
            wire.intercept("notifications/events/event", {"_meta": meta, "cursor": str(i)})
        await asyncio.Future()
    session = SimpleNamespace(_intercept_notification=lambda *args: False, _stamp=lambda *args: None,
                              _dispatcher=SimpleNamespace(send_raw_request=raw))
    wire = EventWire(session)
    async with aclosing(wire.stream({"name": "x"})) as frames:
        with pytest.raises(ConnectionError):
            await anext(frames)


@pytest.mark.asyncio
async def test_push_retries_null_cursor_occurrence_without_reopening(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    route = {"mcp_event": {"server": "s", "name": "x", "arguments": {}, "mode": "push"}}
    events._write_route("r", route)
    attempts, streams = [], []
    async def stream(params):
        streams.append(params)
        assert len(streams) == 1
        yield "active", {}
        yield "event", {"eventId": "once"}
        yield "terminated", {"error": {"code": -32023}}
    async def admit(name, route, frame):
        attempts.append(frame["eventId"])
        if len(attempts) == 1:
            raise ConnectionError("temporary outage")
    monkeypatch.setattr(delivery, "admit", admit)
    wire = SimpleNamespace(types={"x": {}}, stream=stream)
    await delivery._read(SimpleNamespace(session=SimpleNamespace(hermes_events=wire), _config={}), "r", route)
    assert attempts == ["once", "once"] and len(streams) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["push", "poll"])
async def test_reader_stops_if_route_changes_during_admission(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    route = {"mcp_event": {"name": "x", "server": "s", "arguments": {}, "mode": mode}}
    events._write_route("route", route)
    events.store_cursor("route", "original")
    replacement = {**route, "deliver": "log"}
    admitted = []

    async def replace(name, old_route, occurrence):
        admitted.append(occurrence["eventId"])
        assert events._write_route(name, replacement, expected=old_route)

    async def stream(params):
        yield "event", {"eventId": "one", "cursor": "changed"}
        pytest.fail("stale reader consumed another frame")

    async def poll(session, method, params):
        return {"events": [{"eventId": "one"}, {"eventId": "two"}], "cursor": "changed"}

    monkeypatch.setattr(delivery, "admit", replace)
    monkeypatch.setattr(events, "_send", poll)
    wire = SimpleNamespace(types={"x": {}}, stream=stream)
    server = SimpleNamespace(session=SimpleNamespace(hermes_events=wire), _config={})
    with pytest.raises(asyncio.CancelledError):
        await delivery._read(server, "route", route)
    assert admitted == ["one"]
    assert events._load_state()["route"] == {"cursor": "original"}
