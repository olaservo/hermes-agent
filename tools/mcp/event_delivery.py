"""Connection-scoped readers for SEP-3415 poll and push subscriptions."""
import asyncio
import base64
import hashlib
import hmac
import json
import logging
import random
import time
from contextlib import aclosing

import aiohttp

from hermes_cli import webhook
from hermes_cli.active_sessions import _FileLock
from tools.mcp import events

logger = logging.getLogger(__name__)


async def admit(route_name, route, payload):
    """Use the gateway's existing signed ingress, including its durable admission and dedup."""
    name = route["mcp_event"]["name"]
    event_id = payload.get("eventId")
    if not isinstance(event_id, str) or not event_id or payload.get("name") != name:
        raise ValueError("Invalid event occurrence")
    occurrence = {key: payload[key] for key in ("name", "eventId", "timestamp", "data")}
    if (await asyncio.to_thread(events._load_routes, route["mcp_event"]["server"])).get(route_name) != route:
        raise RuntimeError("Subscription removed or replaced")
    status = await _gateway_delivery(route_name, route, occurrence, event_id)
    if route.get("coalesce") and status in ("coalesced", "duplicate"):
        receipt = "mcp-event:" + event_id
        # A duplicate may still be waiting for the debounce timer. Only the admission
        # receipt proves the gateway committed the group (including superseded IDs).
        async with asyncio.timeout(float(route["coalesce"].get("max_wait_seconds", 300)) + 30):
            while receipt not in (await asyncio.to_thread(events._load_state)).get(route_name, {}).get("admitted_ids", []):
                await asyncio.sleep(0.25)
        return
    if status not in ("accepted", "duplicate"):
        raise RuntimeError(f"Gateway did not confirm event admission ({status})")


async def _gateway_delivery(route_name, route, payload, identity):
    body = json.dumps(payload, separators=(",", ":")).encode()
    delivery_id = hashlib.sha256(identity.encode()).hexdigest()
    timestamp = str(int(time.time()))
    signed = delivery_id.encode() + b"." + timestamp.encode() + b"." + body
    key = base64.b64decode(route["secret"].removeprefix("whsec_"), validate=True)
    signature = base64.b64encode(hmac.digest(key, signed, "sha256")).decode()
    headers = {"webhook-id": delivery_id, "webhook-timestamp": timestamp, "webhook-signature": "v1," + signature,
               "Content-Type": "application/json"}
    port = int((webhook._get_webhook_config().get("extra") or {}).get("port", 8644))
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as client:
        async with client.post(f"http://127.0.0.1:{port}/webhooks/{route_name}", data=body,
                               headers=headers, allow_redirects=False) as response:
            response.raise_for_status()
            result = await response.json()
            return result.get("status")


async def finish(route_name, route, error):
    logger.warning("Event subscription %s ended: %s", route_name, error)
    if route.get("deliver", "log") != "log":
        # The normal signed control path both removes the route and notifies its destination.
        # A recreated route has a fresh secret. A retry of its predecessor must have a different message ID.
        identity = "terminated:" + route["secret"]
        await _gateway_delivery(route_name, route, {"type": "terminated", "error": error}, identity)
        return
    await asyncio.to_thread(events._write_route, route_name, None, expected=route)


async def watch(server, route_name, route):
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


class _Reader:
    def __init__(self, server, route_name, route, state):
        self.server = server
        self.name = route_name
        self.route = route
        self.event = route["mcp_event"]
        self.push = self.event["mode"] == "push"
        self.cursor = state.get("cursor")
        self.recent = list(state.get("recent", []))
        self.delay = 1 if self.push else 30
        self.resume = True

    async def admit_occurrence(self, occurrence):
        retry_delay = 1
        while True:
            try:
                await admit(self.name, self.route, occurrence)
                return
            except (aiohttp.ClientError, OSError, RuntimeError) as exc:
                routes = await asyncio.to_thread(events._load_routes, self.event["server"])
                if routes.get(self.name) != self.route:
                    raise asyncio.CancelledError("Subscription removed or replaced") from exc
                logger.warning("Event %s on %s awaiting local admission: %s", occurrence["eventId"], self.name, exc)
                await asyncio.sleep(retry_delay)
                retry_delay = min(30, retry_delay * 2)

    async def checkpoint(self, value, occurrence=None):
        if value is not None and not isinstance(value, str):
            raise ValueError("Invalid event cursor")
        if occurrence is not None and occurrence["eventId"] not in self.recent:
            await self.admit_occurrence(occurrence)
            self.recent.append(occurrence["eventId"])
            del self.recent[:-128]
        if value == self.cursor and occurrence is None:
            return

        def save(states):
            entry = states.setdefault(self.name, {})
            entry["recent"] = self.recent.copy()
            if value is None:
                entry.pop("cursor", None)
            else:
                entry["cursor"] = value
            return True

        saved = await asyncio.to_thread(events._mutate_state, save, route_must_exist=self.name, expected_route=self.route)
        if not saved:
            raise asyncio.CancelledError("Subscription removed or replaced")
        self.cursor = value

    async def terminate(self, error):
        def save(states):
            states.setdefault(self.name, {})["termination"] = error
            return True
        if await asyncio.to_thread(events._mutate_state, save, route_must_exist=self.name, expected_route=self.route):
            await finish(self.name, self.route, error)

    async def read_stream(self, params):
        session = self.server.session
        if self.event["name"] not in session.hermes_events.types:
            await events._descriptors(session)
        async with aclosing(session.hermes_events.stream(params)) as frames:
            async for kind, frame in frames:
                if kind == "terminated":
                    await self.terminate(frame.get("error") or {})
                    return
                if kind == "error":
                    logger.warning("Event stream %s: %s", self.name, frame.get("error"))
                elif kind in ("active", "heartbeat", "event"):
                    if kind == "active":
                        self.delay = 1
                        if frame.get("truncated"):
                            logger.warning("Replay truncated for %s", self.name)
                    await self.checkpoint(frame.get("cursor"), frame if kind == "event" else None)
        raise ConnectionError("MCP event stream closed without termination")

    async def read_page(self, params):
        reply = await events._send(self.server.session, "events/poll", params)
        if reply.get("truncated"):
            logger.warning("Replay truncated for %s", self.name)
        for occurrence in reply["events"]:
            # Remember each admitted ID. Commit the page cursor once every occurrence lands.
            await self.checkpoint(self.cursor, occurrence)
        await self.checkpoint(reply.get("cursor"))
        self.resume = False
        self.delay = 30
        floor = max(1, int(self.server._config.get("event_poll_floor_ms", 1000)))
        await asyncio.sleep(0 if reply.get("hasMore") else max(floor, reply.get("nextPollMs") or 0) / 1000)

    async def run(self):
        while True:
            params = {"name": self.event["name"], "arguments": self.event["arguments"], "cursor": self.cursor}
            if self.resume and self.cursor is not None:
                params["maxAgeMs"] = int(self.server._config.get("event_max_age_ms", 86400000))
            try:
                if self.push:
                    await self.read_stream(params)
                    return
                await self.read_page(params)
            except Exception as exc:
                code = getattr(exc, "code", None)
                if code in events._TERMINAL_REFRESH_CODES:
                    await self.terminate({"code": code, "message": str(exc)[:200]})
                    return
                if (await asyncio.to_thread(events._load_state)).get(self.name, {}).get("termination") is not None:
                    # The supervisor retries notification from the saved terminal state.
                    return
                if self.push and code == -32020:
                    self.server.session.hermes_events.types.pop(self.event["name"], None)
                logger.warning("Event reader %s retrying in %ss: %s", self.name, self.delay, exc, exc_info=True)
                await asyncio.sleep(random.uniform(self.delay / 2, self.delay) if self.push else self.delay)
                self.delay = min(30 if self.push else 300, 2 * self.delay)
                self.resume = True


async def _read(server, route_name, route):
    state = (await asyncio.to_thread(events._load_state)).get(route_name, {})
    await _Reader(server, route_name, route, state).run()


async def supervise(server):
    workers = {}
    try:
        while True:
            routes = await asyncio.to_thread(events._load_routes, server.name)
            desired = {key: route for key, route in routes.items()
                       if route.get("enabled", True) and route.get("deliver") != "session"
                       and route["mcp_event"].get("mode") in ("push", "poll")}
            for key, (route, task) in list(workers.items()):
                if task.done() or desired.get(key) != route:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    if not task.cancelled() and (error := task.exception()) is not None:
                        logger.warning("Event worker %s stopped: %s", key, error, exc_info=error)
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
