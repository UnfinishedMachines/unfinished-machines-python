"""Send agent events and traces to Unfinished Machines.

    import unfinished_machines as um

    um.init()                                   # reads UM_WRITE_KEY
    turn = um.begin(user_id="user_1", event="chat_message", input="hello")
    turn.finish(output="hi there")
    um.flush()
"""

from __future__ import annotations

import logging
from typing import Any

__version__ = "0.1.1"

from .client import Client, FlushResult
from .decorators import current, interaction, task, tool
from .interaction import Interaction, ToolCall
from .reader import ReadError, Reader

__all__ = [
    "Client",
    "FlushResult",
    "Interaction",
    "ReadError",
    "Reader",
    "ToolCall",
    "begin",
    "current",
    "flush",
    "identify",
    "init",
    "interaction",
    "resume",
    "shutdown",
    "task",
    "tool",
    "track_ai",
    "track_indicator",
]

_log = logging.getLogger("unfinished_machines")
_client: Client | None = None


def init(api_key: str | None = None, **options: Any) -> Client:
    """Set up the default client. Options are those of `Client`."""
    global _client
    if _client is not None:
        _client.shutdown()
    _client = Client(api_key, **options)
    return _client


def _default() -> Client:
    global _client
    if _client is None:
        _client = Client()
    return _client


def begin(user_id: str, event: str, **fields: Any) -> Interaction:
    return _default().begin(user_id, event, **fields)


def resume(event_id: str, **fields: Any) -> Interaction:
    return _default().resume(event_id, **fields)


def track_ai(user_id: str, event: str, **fields: Any) -> str | None:
    return _default().track_ai(user_id, event, **fields)


def track_indicator(event_id: str, name: str, **fields: Any) -> None:
    _default().track_indicator(event_id, name, **fields)


def identify(user_id: str, traits: dict[str, Any]) -> None:
    _default().identify(user_id, traits)


def flush(timeout: float | None = None) -> FlushResult:
    return _default().flush(timeout)


def shutdown(timeout: float | None = None) -> FlushResult:
    return _default().shutdown(timeout)
