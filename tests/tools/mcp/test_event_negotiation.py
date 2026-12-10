"""Discovery and fallback for an Events-enabled MCP connection."""
import asyncio

import pytest

from tools.mcp.connection import MCPServerTask


class _Err(Exception):
    def __init__(self, code, msg="err"):
        super().__init__(msg)
        self.error = type("E", (), {"code": code})()


class _Session:
    def __init__(self, init=None, disc=None):
        self._init = init
        self._disc = disc
        self.calls = []

    async def initialize(self):
        self.calls.append("initialize")
        if isinstance(self._init, Exception):
            raise self._init
        return self._init

    async def discover(self):
        self.calls.append("discover")
        if isinstance(self._disc, Exception):
            raise self._disc
        return self._disc


def _task(protocol=None):
    t = MCPServerTask("negotest")
    t._config = {} if protocol is None else {"protocol": protocol}
    return t


def _run(coro):
    return asyncio.run(coro)


@pytest.mark.parametrize("protocol", ["auto", "stateless"])
@pytest.mark.parametrize("code", [-32020, -32021, -32022])
def test_events_preserves_modern_discovery_errors(protocol, code):
    task = _task(protocol)
    task._config.update(events=True, url="https://example.com/mcp")
    session = _Session(disc=_Err(code))
    with pytest.raises(_Err):
        _run(task._negotiate_session(session, 1))
    assert session.calls == ["discover"]


def test_events_plain_http_400_and_stdio_timeout_try_legacy():
    task = _task()
    task._config.update(events=True, url="https://example.com/mcp")
    task._http_rejection["status"] = 400
    session = _Session(init="legacy", disc=_Err(-32603, "Server returned an error response"))
    assert _run(task._negotiate_session(session, 1)) == "legacy"
    del task._config["url"]
    session = _Session(init="legacy", disc=asyncio.TimeoutError())
    assert _run(task._negotiate_session(session, 1)) == "legacy"


def test_events_discovery_runs_without_initialize_preflight(monkeypatch):
    from tools.mcp import errors
    monkeypatch.setattr(errors, "_validate_remote_mcp_url", lambda *_: None)
    task = MCPServerTask("modern")
    monkeypatch.setattr(task, "_preflight_content_type", lambda *a, **kw: pytest.fail("legacy preflight"))
    assert asyncio.run(task._prepare_run({"url": "https://example.com/mcp", "events": True}))
