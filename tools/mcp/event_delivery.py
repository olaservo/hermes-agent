"""Session-owned readers for SEP-3415 poll and push subscriptions."""
import asyncio
import base64
import hashlib
import hmac
import json
import logging
import random
import re
import time
import uuid
from contextlib import aclosing

from tools.mcp import events

logger = logging.getLogger(__name__)
PROCESS_ID = uuid.uuid4().hex


def choose_mode(offered, requested, callback):
    usable = [mode for mode in ("webhook", "push", "poll")
              if mode in offered and (mode != "webhook" or callback)]
    if requested:
        if requested not in usable:
            raise ValueError(f"Cannot use {requested!r}. Available delivery modes: {usable}")
        return requested
    if not usable:
        raise ValueError("No usable delivery mode; webhook requires an HTTPS public_url")
    return usable[0]


async def admit(route_name, route, payload):
    """Use the gateway's existing signed ingress, including its durable admission and dedup."""
    name = route["mcp_event"]["name"]
    event_id = payload.get("eventId")
    if not isinstance(event_id, str) or not event_id or payload.get("name") != name:
        raise ValueError("Invalid event occurrence")
    occurrence = {key: payload[key] for key in ("name", "eventId", "timestamp", "data")}
    if (await asyncio.to_thread(events._load_routes, route["mcp_event"]["server"])).get(route_name) != route:
        raise RuntimeError("Subscription removed or replaced")
    if route.get("deliver") == "session":
        from terminal_backends.process_registry import process_registry
        from gateway.platforms.webhook_mcp_events import render_occurrence_data
        values = {**occurrence, "data": render_occurrence_data(occurrence)}
        message = re.sub(r"\{(eventId|timestamp|data)\}", lambda match: str(values[match[1]]), route["prompt"])
        process_registry.completion_queue.put({"type": "mcp_event", "message": message,
            "session_key": route["mcp_event"]["session_key"],
            "parent_session_id": route["mcp_event"].get("parent_session_id"), "session_id": route_name, "event_id": event_id})
        return
    status = await _gateway_delivery(route_name, route, occurrence, event_id)
    if route.get("coalesce") and status in ("coalesced", "duplicate"):
        receipt = "mcp-webhook:" + hashlib.sha256(event_id.encode()).hexdigest()
        # A duplicate may still be waiting for the debounce timer. Only the admission
        # receipt proves the gateway committed the group (including superseded IDs).
        async with asyncio.timeout(float(route["coalesce"].get("max_wait_seconds", 300)) + 30):
            while receipt not in (await asyncio.to_thread(events._load_state)).get(route_name, {}).get("admitted_ids", []):
                await asyncio.sleep(0.25)
        return
    if status not in ("accepted", "duplicate"):
        raise RuntimeError(f"Gateway did not confirm event admission ({status})")


async def _gateway_delivery(route_name, route, payload, identity):
    from hermes_cli.webhook import _get_webhook_config
    import aiohttp

    body = json.dumps(payload, separators=(",", ":")).encode()
    delivery_id = hashlib.sha256(identity.encode()).hexdigest()
    timestamp = str(int(time.time()))
    signed = delivery_id.encode() + b"." + timestamp.encode() + b"." + body
    key = base64.b64decode(route["secret"].removeprefix("whsec_"), validate=True)
    signature = base64.b64encode(hmac.digest(key, signed, "sha256")).decode()
    headers = {"webhook-id": delivery_id, "webhook-timestamp": timestamp, "webhook-signature": "v1," + signature,
               "Content-Type": "application/json"}
    port = int((_get_webhook_config().get("extra") or {}).get("port", 8644))
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as client:
        async with client.post(f"http://127.0.0.1:{port}/webhooks/{route_name}", data=body,
                               headers=headers, allow_redirects=False) as response:
            response.raise_for_status()
            result = await response.json()
            return result.get("status")


async def finish(route_name, route, error):
    logger.warning("Event subscription %s ended: %s", route_name, error)
    if route.get("deliver", "log") == "session":
        from terminal_backends.process_registry import process_registry
        process_registry.completion_queue.put({
            "type": "mcp_event", "message": f"MCP event subscription {route_name} ended (code {error.get('code')}).",
            "session_key": route["mcp_event"]["session_key"],
            "parent_session_id": route["mcp_event"].get("parent_session_id"), "session_id": route_name, "event_id": "terminated", "subscription_ended": True, "subscription_ended": True,
        })
    elif route.get("deliver", "log") != "log":
        # The normal signed control path both removes the route and notifies its destination.
        await _gateway_delivery(route_name, route, {"type": "terminated", "error": error}, "terminated:" + route_name)
        return
    await asyncio.to_thread(events._write_route, route_name, None, expected=route)


async def watch(server, route_name, route):
    from hermes_cli.active_sessions import _FileLock
    # One reader per profile and route, including when gateway and CLI both connect.
    lock_name = hashlib.sha256(route_name.encode()).hexdigest() + ".lock"
    lock = _FileLock(events._state_path().parent / "mcp-event-locks" / lock_name, timeout=0)
    try:
        with lock:
            pending = (await asyncio.to_thread(events._load_state)).get(route_name, {}).get("termination")
            if pending is not None:
                await finish(route_name, route, pending)
                return
            await _read(server, route_name, route)
    except RuntimeError as exc:
        if isinstance(exc.__cause__, BlockingIOError):
            return
        raise


async def _read(server, route_name, route):
    event = route["mcp_event"]
    session = server.session
    push = event["mode"] == "push"
    state = (await asyncio.to_thread(events._load_state)).get(route_name, {})
    cursor = state.get("cursor")
    recent = list(state.get("recent", []))
    resume = True
    delay = 1 if push else 30

    async def checkpoint(value, occurrence=None):
        nonlocal cursor
        if value is not None and not isinstance(value, str):
            raise ValueError("Invalid event cursor")
        if occurrence is not None and occurrence.get("eventId") not in recent:
            retry_delay = 1
            while True:
                try:
                    await admit(route_name, route, occurrence)
                    break
                except (ValueError, KeyError):
                    raise  # Invalid occurrence, not a temporary destination failure.
                except Exception as exc:
                    current = (await asyncio.to_thread(events._load_routes, event["server"])).get(route_name)
                    if current != route:
                        raise asyncio.CancelledError() from exc
                    logger.warning("Event %s on %s awaiting local admission: %s", occurrence["eventId"], route_name, exc)
                    await asyncio.sleep(retry_delay)
                    retry_delay = min(30, retry_delay * 2)
            recent.append(occurrence["eventId"])
            del recent[:-128]
        if value == cursor and occurrence is None:
            return

        def save(states):
            entry = states.setdefault(route_name, {})
            entry["recent"] = recent.copy()
            if value is None:
                entry.pop("cursor", None)
            else:
                entry["cursor"] = value
        await asyncio.to_thread(events._mutate_state, save, route_must_exist=route_name, expected_route=route)
        cursor = value

    async def terminate(error):
        def save(states):
            states.setdefault(route_name, {})["termination"] = error
            return True
        if await asyncio.to_thread(events._mutate_state, save, route_must_exist=route_name, expected_route=route):
            await finish(route_name, route, error)

    while True:
        params = {"name": event["name"], "arguments": event["arguments"], "cursor": cursor}
        if resume and cursor is not None:
            params["maxAgeMs"] = int(server._config.get("event_max_age_ms", 86400000))
        try:
            if push:
                if event["name"] not in session.hermes_events.types:
                    await events._descriptors(session)
                async with aclosing(session.hermes_events.stream(params)) as frames:
                    async for kind, frame in frames:
                        if kind == "terminated":
                            await terminate(frame.get("error") or {})
                            return
                        if kind == "error":
                            logger.warning("Event stream %s: %s", route_name, frame.get("error"))
                        elif kind in ("active", "heartbeat", "event"):
                            if kind == "active":
                                delay = 1
                                if frame.get("truncated"):
                                    logger.warning("Replay truncated for %s", route_name)
                            await checkpoint(frame.get("cursor"), frame if kind == "event" else None)
            else:
                reply = await events._send(session, "events/poll", params)
                if reply.get("truncated"):
                    logger.warning("Replay truncated for %s", route_name)
                for occurrence in reply["events"]:
                    await checkpoint(cursor, occurrence)  # A poll page commits its cursor after every occurrence lands.
                await checkpoint(reply.get("cursor"))
                resume = False
                delay = 30
                floor = max(1, int(server._config.get("event_poll_floor_ms", 1000)))
                await asyncio.sleep(0 if reply.get("hasMore") else max(floor, reply.get("nextPollMs") or 0) / 1000)
        except Exception as exc:
            code = getattr(exc, "code", None)
            if code in events._TERMINAL_REFRESH_CODES:
                await terminate({"code": code, "message": str(exc)[:200]})
                return
            if (await asyncio.to_thread(events._load_state)).get(route_name, {}).get("termination") is not None:
                # The supervisor retries notification from the saved terminal state.
                return
            if push and code == -32020:
                session.hermes_events.types.pop(event["name"], None)
            logger.warning("Event reader %s retrying in %ss: %s", route_name, delay, exc)
            await asyncio.sleep(random.uniform(delay / 2, delay) if push else delay)
            delay = min(30 if push else 300, 2 * delay)
            resume = True


async def supervise(server):
    workers = {}
    try:
        while True:
            routes = await asyncio.to_thread(events._load_routes, server.name)
            desired = {key: route for key, route in routes.items()
                       if route.get("enabled", True) and route["mcp_event"].get("mode") in ("push", "poll")
                       and route["mcp_event"].get("process", PROCESS_ID) == PROCESS_ID}
            for key, (route, task) in list(workers.items()):
                if task.done() or desired.get(key) != route:
                    task.cancel()
                    results = await asyncio.gather(task, return_exceptions=True)
                    if isinstance(results[0], Exception):
                        logger.warning("Event worker %s stopped: %s", key, results[0])
                    del workers[key]
            for key, route in desired.items():
                if key not in workers:
                    workers[key] = (route, asyncio.create_task(watch(server, key, route)))
            await asyncio.sleep(1)
    finally:
        tasks = [task for _, task in workers.values()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
