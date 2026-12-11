"""Webhook deliveries on MCP event routes: the signed verification challenge is echoed without an
agent run, control envelopes update or drop the route, and an occurrence is deduplicated by its
stable event ID across signed deliveries."""

import asyncio
import base64
import hashlib
import hmac
import json
import time
import uuid
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.webhook import WebhookAdapter

SECRET = "whsec_" + base64.b64encode(b"k" * 32).decode()
ROUTE = "mcp-ambush-0123456789ab"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    route = {"secret": SECRET, "prompt": "Event {eventId}: {data.feed_id}", "deliver": "log", "profile": "default",
             "mcp_event": {"server": "ambush", "name": "feed.emission.created", "arguments": {}}}
    (tmp_path / "webhook_subscriptions.json").write_text(json.dumps({ROUTE: route}))
    return tmp_path


def _routes(home):
    return json.loads((home / "webhook_subscriptions.json").read_text())


def _headers(body: bytes, secret: str = SECRET, msg_id=None) -> dict:
    msg_id, timestamp = msg_id or f"msg_{uuid.uuid4().hex}", str(int(time.time()))
    key = base64.b64decode(secret.removeprefix("whsec_"))
    digest = hmac.new(key, f"{msg_id}.{timestamp}.".encode() + body, hashlib.sha256).digest()
    return {"webhook-id": msg_id, "webhook-timestamp": timestamp,
            "webhook-signature": "v1," + base64.b64encode(digest).decode(),
            "X-MCP-Subscription-Id": "sub_1", "Content-Type": "application/json"}


def _app(adapter):
    app = web.Application()
    from tests.gateway.fixtures.webhook_route_authority import mount_authority
    mount_authority(app, adapter)
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)
    return app


async def _post(cli, payload, secret=SECRET, msg_id=None):
    body = json.dumps(payload).encode()
    return await cli.post(f"/webhooks/{ROUTE}", data=body, headers=_headers(body, secret, msg_id))


def _adapter():
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={"host": "127.0.0.1", "port": 0}))
    adapter.handle_message = AsyncMock()
    return adapter


@pytest.mark.asyncio
async def test_verification_challenge_is_echoed_without_a_run(home):
    adapter = _adapter()
    async with TestClient(TestServer(_app(adapter))) as cli:
        resp = await _post(cli, {"type": "verification", "challenge": "nonce-123"})
        assert resp.status == 200 and await resp.json() == {"challenge": "nonce-123"}
        forged = await _post(cli, {"type": "verification", "challenge": "nonce-123"},
                             secret="whsec_" + base64.b64encode(b"x" * 32).decode())
        assert forged.status == 404
    adapter.handle_message.assert_not_called()


@pytest.mark.asyncio
async def test_occurrence_runs_once_across_webhook_retry_and_replay(home):
    adapter = _adapter()
    occurrence = {"eventId": "e-1", "name": "feed.emission.created", "timestamp": "2026-10-16T00:00:00Z",
                  "data": {"feed_id": "f-1"}, "cursor": None}
    async with TestClient(TestServer(_app(adapter))) as cli:
        first = await _post(cli, occurrence, msg_id="retry-me")
        retry = await _post(cli, occurrence, msg_id="retry-me")
        replay = await _post(cli, occurrence, msg_id="replayed-in-new-message")
        assert first.status == 202
        assert retry.status == 200 and (await retry.json())["status"] == "duplicate"
        assert replay.status == 200 and (await replay.json())["status"] == "duplicate"
    adapter.handle_message.assert_awaited_once()
    assert adapter.handle_message.await_args.args[0].text == "Event e-1: f-1"


@pytest.mark.asyncio
async def test_terminated_drops_the_route(home):
    (home / "mcp_event_subscriptions.json").write_text(json.dumps({ROUTE: {"cursor": "c-1"}}))
    adapter = _adapter()
    async with TestClient(TestServer(_app(adapter))) as cli:
        resp = await _post(cli, {"type": "terminated", "error": {"code": -32024, "message": "Forbidden"}})
        assert resp.status == 200
    assert ROUTE not in _routes(home)
    assert ROUTE not in json.loads((home / "mcp_event_subscriptions.json").read_text())
    adapter.handle_message.assert_not_called()


@pytest.mark.asyncio
async def test_gap_remembers_the_fresh_cursor(home):
    adapter = _adapter()
    async with TestClient(TestServer(_app(adapter))) as cli:
        resp = await _post(cli, {"type": "gap", "cursor": "c-9"})
        assert resp.status == 200
    assert json.loads((home / "mcp_event_subscriptions.json").read_text())[ROUTE]["cursor"] == "c-9"
    adapter.handle_message.assert_not_called()


@pytest.mark.asyncio
async def test_subscription_state_changes_do_not_strand_an_admitted_run(home):
    # The durable admission pins a digest of the route config, and the reply leg refuses a route
    # that changed since. The cursor and the grant change all the time, so they must live outside it.
    from gateway.platforms.webhook_delivery import retained_destination
    from tools.mcp import events
    routes = _routes(home)
    routes[ROUTE].update(deliver="telegram", deliver_extra={"chat_id": "42"})
    (home / "webhook_subscriptions.json").write_text(json.dumps(routes))
    adapter = _adapter()
    occurrence = {"name": "feed.emission.created", "timestamp": "2026-10-16T00:00:00Z", "data": {"feed_id": "f-1"}}
    async with TestClient(TestServer(_app(adapter))) as cli:
        assert (await _post(cli, {**occurrence, "eventId": "e-1", "cursor": "c-1"}, msg_id="first")).status == 202
        chat_id = adapter.handle_message.await_args_list[0].args[0].source.chat_id
        destination = retained_destination(adapter, chat_id)
        assert (await _post(cli, {**occurrence, "eventId": "e-2", "cursor": "c-2"})).status == 202
        assert (await _post(cli, {"type": "gap", "cursor": "c-3"})).status == 200
        events._store_grant(ROUTE, {"id": "sub_1", "refreshBefore": "2026-10-17T00:00:00Z", "cursor": "c-4"},
                            "https://hermes.example.com/webhooks/" + ROUTE)
        assert retained_destination(adapter, chat_id) == destination
        retry = await _post(cli, {**occurrence, "eventId": "e-1", "cursor": "c-4"}, msg_id="first")  # watermark moved on
        assert retry.status == 200 and (await retry.json())["status"] == "duplicate"
    assert _routes(home)[ROUTE] == routes[ROUTE]


@pytest.mark.asyncio
async def test_an_unknown_control_envelope_is_acknowledged_without_a_run(home):
    # The sketch: any body with a top-level ``type`` is a control envelope, including types a later
    # revision adds. None of them may start an agent run.
    adapter = _adapter()
    async with TestClient(TestServer(_app(adapter))) as cli:
        resp = await _post(cli, {"type": "paused", "reason": "maintenance"})
        assert resp.status == 200 and (await resp.json())["status"] == "ignored"
        odd = await _post(cli, {"type": {"not": "a string"}})
        assert odd.status == 200
    adapter.handle_message.assert_not_called()


@pytest.mark.asyncio
async def test_the_event_payload_reaches_the_prompt_whole(home):
    from tools.mcp.events import _event_prompt
    routes = _routes(home)
    routes[ROUTE]["prompt"] = _event_prompt("ambush", "feed.emission.created", "Explain it.")
    (home / "webhook_subscriptions.json").write_text(json.dumps(routes))
    adapter = _adapter()
    text = "b" * 10_000
    occurrence = {"name": "feed.emission.created", "timestamp": "2026-10-16T00:00:00Z", "cursor": None}
    async with TestClient(TestServer(_app(adapter))) as cli:
        assert (await _post(cli, {**occurrence, "eventId": "e-big",
                                  "data": {"text": text, "note": "{eventId}"}})).status == 202
        assert (await _post(cli, {**occurrence, "eventId": "e-huge", "data": {"text": "h" * 50_000}})).status == 202
    big, huge = (call.args[0].text for call in adapter.handle_message.await_args_list)
    assert text in big and big.endswith("Explain it.")
    assert '"note": "{eventId}"' in big  # payload text is never read as a placeholder
    assert "truncated" in huge and len(huge) < 40_000

@pytest.mark.asyncio
async def test_poll_push_relay_uses_gateway_admission(home, monkeypatch):
    from tools.mcp.event_delivery import admit
    route = _routes(home)[ROUTE]
    adapter = _adapter()
    payload = {"name": "feed.emission.created", "eventId": "once", "timestamp": "now", "data": {"feed_id": "1"}}
    async with TestClient(TestServer(_app(adapter))) as client:
        monkeypatch.setattr("hermes_cli.webhook._get_webhook_config", lambda: {"extra": {"port": client.port}})
        await admit(ROUTE, route, payload)
        await admit(ROUTE, route, payload)
    adapter.handle_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_refused_admission_does_not_advance_webhook_cursor(home):
    from tools.mcp.events import _load_state
    adapter = _adapter()
    adapter._admit_agent_run = AsyncMock(return_value=None)
    async with TestClient(TestServer(_app(adapter))) as client:
        response = await _post(client, {"eventId": "pending", "data": {}, "cursor": "unadmitted"})
        assert response.status == 503
    assert ROUTE not in _load_state()

@pytest.mark.asyncio
async def test_coalesced_reader_waits_for_durable_gateway_receipt(home, monkeypatch):
    from tools.mcp import events
    from tools.mcp.event_delivery import admit
    route = _routes(home)[ROUTE]
    route["mcp_event"]["mode"] = "push"
    route["coalesce"] = {"key": "data.feed_id", "window_seconds": 0.01, "max_wait_seconds": 1}
    events._write_route(ROUTE, route)
    adapter = _adapter()
    payload = {"name": "feed.emission.created", "eventId": "grouped", "timestamp": "now", "data": {"feed_id": "1"}}
    async with TestClient(TestServer(_app(adapter))) as client:
        monkeypatch.setattr("hermes_cli.webhook._get_webhook_config", lambda: {"extra": {"port": client.port}})
        await admit(ROUTE, route, payload)
        assert events._load_state()[ROUTE]["admitted_ids"]
    adapter.handle_message.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [{}, {"cursor": None}, {"cursor": ""}])
async def test_admitted_webhook_replaces_old_watermark(home, payload):
    from tools.mcp import events
    from gateway.platforms.webhook_mcp_events import checkpoint_admitted
    route = {"mcp_event": {"name": "x", "server": "s", "arguments": {}}}
    events._write_route(ROUTE, route)
    events.store_cursor(ROUTE, "old")
    await checkpoint_admitted(ROUTE, route, payload)
    state = events._load_state()[ROUTE]
    if payload.get("cursor") is None:
        assert "cursor" not in state
    else:
        assert state["cursor"] == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["push", "poll"])
async def test_restarted_reader_replays_over_http_without_repeating_the_run(tmp_path, monkeypatch, mode):
    from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
    from tests.tools.mcp.fixtures.runtime import get_server_entry
    from tests.waiting import wait_until
    from tools.mcp import events, runtime
    from tools.mcp.manager import discover_mcp_tools

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    adapter = _adapter()
    route_name = events._route_name("source", "pr.merged", {})
    first = {"name": "pr.merged", "eventId": "one", "timestamp": "2026-10-16T00:00:00Z", "data": {}, "cursor": "c1"}
    second = {**first, "eventId": "two", "cursor": "c2"}

    def run_connection(target, subscribe=False):
        with reset_mcp_state():
            discover_mcp_tools()
            if subscribe:
                _, server = get_server_entry("source")
                result = runtime._run_on_mcp_loop(lambda: events._subscribe_event(
                    server.session, {"name": "pr.merged", "delivery": mode, "deliver": "log"}, "source"), timeout=10)
                assert result["subscribed"]["delivery"] == mode
            wait_until(lambda: events._load_state().get(route_name, {}).get("cursor") == target,
                       timeout=30, what=f"{mode} durable cursor {target}")

    with RunningFakeHttpMcpServer(events=True) as source:
        async with TestClient(TestServer(_app(adapter))) as gateway:
            # JSON is also YAML. This config and the durable gateway authority share the same temporary profile.
            config = {"platforms": {"webhook": {"enabled": True, "extra": {"port": gateway.port}}},
                      "mcp_servers": {"source": {"url": source.url, "events": True, "event_max_age_ms": 12345}}}
            (tmp_path / "config.yaml").write_text(json.dumps(config))
            source.faults.event_pages[None if mode == "push" else "start"] = [first]
            await asyncio.to_thread(run_connection, "c1", True)
            assert adapter.handle_message.await_count == 1
            source.faults.events_seen.clear()
            source.faults.event_pages["c1"] = [first, second]
            await asyncio.to_thread(run_connection, "c2")
            method = "events/stream" if mode == "push" else "events/poll"
            resumed = next(params for name, params in source.faults.events_seen if name == method)
            assert (resumed["cursor"], resumed["maxAgeMs"]) == ("c1", 12345)
            assert events._load_state()[route_name]["recent"] == ["one", "two"]
            assert adapter.handle_message.await_count == 2

@pytest.mark.asyncio
async def test_recreated_route_receives_its_own_termination(home, monkeypatch):
    from tools.mcp import event_delivery, events

    route = _routes(home)[ROUTE]
    route.update(deliver="telegram", deliver_extra={"chat_id": "42"})
    route["mcp_event"]["mode"] = "push"
    adapter = _adapter()
    adapter._handle_deliver_only = AsyncMock()
    async with TestClient(TestServer(_app(adapter))) as gateway:
        monkeypatch.setattr("hermes_cli.webhook._get_webhook_config", lambda: {"extra": {"port": gateway.port}})
        for _ in range(2):
            route["secret"] = events._new_secret()
            events._write_route(ROUTE, route)
            await event_delivery.finish(ROUTE, route, {"code": -32023})
            assert ROUTE not in _routes(home)
    assert adapter._handle_deliver_only.await_count == 2
