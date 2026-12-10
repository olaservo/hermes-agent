"""SEP-3415 routing and ordered stream notifications for mcp 2.3.0.

The SDK's public notification bindings dispatch asynchronously and send_request
does not expose the request ID. Keep the version-specific hooks in this module.
"""
import asyncio
import logging
import uuid
from collections.abc import Mapping

from mcp.shared.exceptions import MCPError
from mcp.shared.inbound import (
    MCP_NAME_HEADER, encode_header_value, find_invalid_x_mcp_header,
    mcp_param_headers, x_mcp_header_map,
)

from tools.mcp import event_delivery, events

logger = logging.getLogger(__name__)
PREFIX = "notifications/events/"
NAMED = {"events/poll", "events/stream", "events/subscribe", "events/unsubscribe"}


class EventWire:
    @staticmethod
    def start_readers(server):
        async def run():
            async with asyncio.TaskGroup() as group:
                group.create_task(events.run_refresh_loop(server))
                group.create_task(event_delivery.supervise(server))
        return asyncio.create_task(run())

    def __init__(self, session, *, stdio=False):
        self.stdio = stdio
        self.session = session
        self.types = {}
        self.truncated = False
        self.streams = {}
        self.original_intercept = session._intercept_notification
        session._intercept_notification = self.intercept
        session.hermes_events = self

    @staticmethod
    def validated_types(descriptors):
        for descriptor in descriptors:
            schema = descriptor.get("inputSchema") or {}
            reason = find_invalid_x_mcp_header(schema)
            if reason is None:
                yield descriptor
            else:
                logger.warning("Dropping event type %r: invalid x-mcp-header (%s)", descriptor.get("name"), reason)

    def configure_headers(self):
        stamp = self.session._stamp

        def stamp_events(data, opts):
            stamp(data, opts)
            if data["method"] in NAMED:
                params = data["params"]
                name = params["name"]
                headers = opts.setdefault("headers", {})
                headers[MCP_NAME_HEADER] = encode_header_value(name)
                descriptor = self.types.get(name)
                if descriptor is None and self.truncated:
                    raise ValueError(f"Event type {name!r} not found before the listing page limit")
                if descriptor is None:
                    raise MCPError(-32023, f"Event type {name!r} unavailable in events/list")
                mapping = x_mcp_header_map(descriptor.get("inputSchema") or {})
                headers.update(mcp_param_headers(mapping, params.get("arguments") or {}))

        self.session._stamp = stamp_events

    def intercept(self, method, params):
        if method.startswith(PREFIX) and isinstance(params, Mapping):
            meta = params.get("_meta")
            key = meta.get("io.modelcontextprotocol/subscriptionId") if isinstance(meta, Mapping) else None
            if isinstance(key, str) and (queue := self.streams.get(key)) is not None:
                if queue.full():
                    # Replay from the last admitted cursor rather than dropping a frame.
                    self.streams.pop(key)
                    while not queue.empty():
                        queue.get_nowait()
                    queue.put_nowait(("overflow", {}))
                else:
                    queue.put_nowait((method[len(PREFIX):], params))
                return True
        return self.original_intercept(method, params)

    async def stream(self, params):
        key = "events-" + uuid.uuid4().hex
        queue = self.streams[key] = asyncio.Queue(maxsize=256)
        data = {"method": "events/stream", "params": dict(params)}
        opts = {"request_id": key}
        async def drive():
            try:
                self.session._stamp(data, opts)
                await self.session._dispatcher.send_raw_request(data["method"], data["params"], opts)
            except asyncio.CancelledError:
                raise
            except Exception:
                await queue.put(("closed", None))
                raise
            else:
                await queue.put(("closed", None))

        driver = asyncio.create_task(drive())
        timeout = 90
        active = False
        try:
            while True:
                kind, frame = await asyncio.wait_for(queue.get(), timeout)
                if kind == "closed":
                    await driver  # Propagate the original SDK failure to the reader.
                if kind in ("closed", "overflow"):
                    raise ConnectionError("MCP event stream ended or overflowed")
                if kind == "active":
                    heartbeat = frame["heartbeatMs"]
                    if not isinstance(heartbeat, int) or heartbeat <= 0:
                        raise ValueError("invalid event stream heartbeatMs")
                    active = True
                    timeout = None if self.stdio else 3 * heartbeat / 1000
                elif not active and kind != "terminated":
                    raise ValueError("event stream frame before active")
                yield kind, frame
        finally:
            self.streams.pop(key, None)
            driver.cancel()
            await asyncio.gather(driver, return_exceptions=True)
