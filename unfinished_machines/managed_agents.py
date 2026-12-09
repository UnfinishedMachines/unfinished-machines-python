"""Record Claude Managed Agents sessions: `wrap(client, user_id=...)`.

The agent runs at Anthropic, so there is nothing in this process to trace. What the
app does see is the session's events: the messages it sends and the stream it reads.
The wrapper watches both, on the client it is given, and records each turn as one event
with a span for each model request and each tool call.
"""
from __future__ import annotations

import logging
import threading
from datetime import UTC, datetime
from typing import Any

from opentelemetry.trace import Status, StatusCode

from .interaction import Interaction

log = logging.getLogger("unfinished_machines")

EVENT = "managed_agent_session"
MAX_SEEN = 20_000
# What starts a tool call, and for each kind of result the field that names its call.
TOOL_USES = {"agent.tool_use": "tool", "agent.mcp_tool_use": "mcp", "agent.custom_tool_use": "custom"}
TOOL_RESULTS = {"agent.tool_result": "tool_use_id", "agent.mcp_tool_result": "mcp_tool_use_id",
                "user.custom_tool_result": "custom_tool_use_id", "user.tool_result": "tool_use_id"}


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _nanos(value: Any) -> int | None:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    whole = value.replace(microsecond=0)
    return int(whole.timestamp()) * 1_000_000_000 + value.microsecond * 1000


def _text(content: Any) -> str:
    """The text of a list of content blocks."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        value = _get(block, "text")
        if isinstance(value, str):
            parts.append(value)
    return "\n".join(parts)


class _Turn:
    def __init__(self, interaction: Interaction):
        self.interaction = interaction
        self.answer = ""
        self.tools: dict[str, tuple[str, str, Any, int | None]] = {}
        self.requests: dict[str, int | None] = {}
        self.error = ""


class _Stream:
    """The SDK's stream, with each event shown to the recorder before the app gets it."""

    def __init__(self, inner: Any, see: Any):
        self._inner = inner
        self._see = see
        self._iterator: Any = None

    def __iter__(self) -> Any:
        for event in self._inner:
            self._see(event)
            yield event

    def __next__(self) -> Any:
        if self._iterator is None:
            self._iterator = iter(self)
        return next(self._iterator)

    def __enter__(self) -> _Stream:
        self._inner.__enter__()
        return self

    def __exit__(self, *exc: Any) -> Any:
        return self._inner.__exit__(*exc)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class Recorder:
    """What `wrap` installs. One per wrapped client."""

    def __init__(self, um_client: Any, user_id: str, convo_id: str | None, event: str,
                 properties: dict[str, Any] | None):
        self._um = um_client
        self._user_id = user_id
        self._convo_id = convo_id
        self._event = event
        self._properties = dict(properties or {})
        self._lock = threading.Lock()
        self._turns: dict[str, _Turn] = {}
        self._models: dict[str, str] = {}
        self._seen: dict[str, None] = {}

    # --- what the app sends ---

    def session_created(self, session: Any) -> None:
        model = _get(_get(_get(session, "agent"), "model"), "id")
        if isinstance(model, str) and _get(session, "id"):
            self._models[_get(session, "id")] = model

    def sent(self, session_id: str, events: Any) -> None:
        for event in events or []:
            if _get(event, "type") == "user.message":
                self._begin(session_id, _text(_get(event, "content")))

    def _begin(self, session_id: str, text: str) -> None:
        with self._lock:
            turn = self._turns.get(session_id)
            if turn is not None:
                return                         # queued behind a turn that is still open
            interaction = self._um.begin(
                self._user_id, self._event, input=text, convo_id=self._convo_id or session_id,
                properties={**self._properties, "anthropic.session.id": session_id})
            interaction._leave()               # the turn is not this thread's current one
            self._turns[session_id] = _Turn(interaction)

    # --- what the stream shows ---

    def saw(self, session_id: str, event: Any) -> None:
        try:
            self._saw(session_id, event)
        except Exception:
            log.debug("could not record a session event", exc_info=True)

    def _saw(self, session_id: str, event: Any) -> None:
        kind, event_id = _get(event, "type"), _get(event, "id")
        if not isinstance(kind, str):
            return
        if event_id:                           # a stream reopened after a drop repeats nothing,
            if event_id in self._seen:         # but a history fetch shown to us might
                return
            self._seen[event_id] = None
            if len(self._seen) > MAX_SEEN:
                del self._seen[next(iter(self._seen))]
        at = _nanos(_get(event, "processed_at"))
        if kind == "user.message":
            self._begin(session_id, _text(_get(event, "content")))
            return
        turn = self._turns.get(session_id)
        if turn is None:
            return
        if kind == "agent.message":
            turn.answer = _text(_get(event, "content")) or turn.answer
        elif kind in TOOL_USES:
            name = _get(event, "name") or "tool"
            if kind == "agent.mcp_tool_use" and _get(event, "mcp_server_name"):
                name = f"{_get(event, 'mcp_server_name')}.{name}"
            turn.tools[event_id] = (TOOL_USES[kind], name, _get(event, "input"), at)
        elif kind in TOOL_RESULTS:
            call = turn.tools.pop(_get(event, TOOL_RESULTS[kind]), None)
            if call is not None:
                source, name, tool_input, start = call
                failed = bool(_get(event, "is_error"))
                output = _text(_get(event, "content"))
                self._span(turn, "tool", name, start, at, {
                    "traceloop.entity.output": turn.interaction._clean(output),
                    "anthropic.tool.source": source,
                }, tool_input, error=output if failed else "")
        elif kind == "span.model_request_start":
            turn.requests[event_id] = at
        elif kind == "span.model_request_end":
            usage = _get(event, "model_usage")
            read = int(_get(usage, "cache_read_input_tokens") or 0)
            written = int(_get(usage, "cache_creation_input_tokens") or 0)
            model = self._models.get(session_id, "")
            attributes = {
                "gen_ai.operation.name": "chat", "gen_ai.provider.name": "anthropic",
                # As in OpenTelemetry's conventions, input tokens include the cache's.
                "gen_ai.usage.input_tokens": int(_get(usage, "input_tokens") or 0) + read + written,
                "gen_ai.usage.output_tokens": int(_get(usage, "output_tokens") or 0),
                "gen_ai.usage.cache_read.input_tokens": read,
                "gen_ai.usage.cache_write.input_tokens": written,
            }
            if model:
                attributes["gen_ai.request.model"] = model
            start = turn.requests.pop(_get(event, "model_request_start_id"), None)
            self._span(turn, "llm", "model_request", start, at, attributes, None,
                       error="the model request failed" if _get(event, "is_error") else "")
        elif kind == "session.error":
            error = _get(event, "error")
            turn.error = str(_get(error, "message") or _get(error, "type") or "error")[:2000]
        elif kind == "session.status_idle":
            reason = _get(_get(event, "stop_reason"), "type") or ""
            if reason != "requires_action":    # that one waits on the app; the turn goes on
                self._finish(session_id, reason)
        elif kind == "session.status_terminated":
            self._finish(session_id, "terminated")

    def _span(self, turn: _Turn, kind: str, name: str, start: int | None, end: int | None,
              attributes: dict[str, Any], span_input: Any, error: str = "") -> None:
        tracer = turn.interaction._tracer()
        if tracer is None:
            return
        end = end or start
        span = tracer.start_span(
            f"{name}.{kind}", start_time=start or end,
            attributes={**turn.interaction._attributes(kind, name, span_input), **attributes})
        if error:
            span.set_status(Status(StatusCode.ERROR, turn.interaction._clean(error)[:2000]))
        span.end(end_time=end)

    def _finish(self, session_id: str, reason: str) -> None:
        with self._lock:
            turn = self._turns.pop(session_id, None)
        if turn is None:
            return
        for event_id, (source, name, tool_input, start) in turn.tools.items():
            # A call with no result in the stream: denied, or still waiting when the turn ended.
            self._span(turn, "tool", name, start, start, {"anthropic.tool.source": source},
                       tool_input, error="no result arrived")
        properties = {"stop_reason": reason}
        if turn.error:
            properties["error"] = turn.error
        turn.interaction.finish(output=turn.answer or None, model=self._models.get(session_id),
                                properties=properties)

    def close(self) -> None:
        """Finish the turns still open, as they are. Call it when the app stops watching."""
        for session_id in list(self._turns):
            self._finish(session_id, "not_finished")


def wrap(client: Any, *, user_id: str, convo_id: str | None = None, event: str = EVENT,
         properties: dict[str, Any] | None = None, um_client: Any = None) -> Recorder:
    """Record the Managed Agents sessions that `client` (an `anthropic.Anthropic`) drives.

    Changes `client` in place: its `beta.sessions.create`, `beta.sessions.events.send` and
    `beta.sessions.events.stream` go on working as before and are watched. Returns the
    recorder, whose `close()` finishes any turn that is still open.
    """
    if um_client is None:
        from . import _default
        um_client = _default()
    recorder = Recorder(um_client, user_id, convo_id, event, properties)
    sessions = client.beta.sessions
    events = sessions.events
    create, send, stream = sessions.create, events.send, events.stream

    def watched_create(*args: Any, **kwargs: Any) -> Any:
        session = create(*args, **kwargs)
        try:
            recorder.session_created(session)
            for item in kwargs.get("initial_events") or []:
                recorder.sent(_get(session, "id"), [item])
        except Exception:
            log.debug("could not record a new session", exc_info=True)
        return session

    def watched_send(session_id: str, *args: Any, **kwargs: Any) -> Any:
        try:
            recorder.sent(session_id, kwargs.get("events"))
        except Exception:
            log.debug("could not record sent events", exc_info=True)
        return send(session_id, *args, **kwargs)

    def watched_stream(session_id: str | None = None, *args: Any, **kwargs: Any) -> Any:
        if session_id is None:
            inner = stream(*args, **kwargs)
            session_id = kwargs.get("session_id")
        else:
            inner = stream(session_id, *args, **kwargs)
        return _Stream(inner, lambda e: recorder.saw(session_id, e))

    sessions.create, events.send, events.stream = watched_create, watched_send, watched_stream
    return recorder
