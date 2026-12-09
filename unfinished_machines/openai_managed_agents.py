"""Record OpenAI Agents API sessions: `wrap(client, user_id=...)`.

A session's agent runs at OpenAI, so there is nothing in this process to trace. What the
app does see is the input it sends and the events it reads. The wrapper watches both, on
the `openai` client it is given, and records each turn as one event: its prompt, its final
answer, its token usage, and a span for each tool the agent used.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

from opentelemetry.trace import Status, StatusCode

from .interaction import Interaction

log = logging.getLogger("unfinished_machines")

EVENT = "openai_agent_turn"
TURN_SPAN = "openai.agent.turn"
MAX_DONE = 10_000
TURN_ENDS = {"agent.session.turn.completed": "completed", "agent.session.turn.failed": "failed",
             "agent.session.turn.cancelled": "cancelled"}


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _plain(value: Any) -> Any:
    """A model object as plain data."""
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            return dump(mode="json", exclude_none=True)
        except Exception:
            return str(value)
    return value


def _text(content: Any) -> str:
    """The text of a string, or of a list of content parts."""
    if isinstance(content, str):
        return content
    parts = []
    for part in content or []:
        value = _get(part, "text")
        if isinstance(value, str):
            parts.append(value)
    return "\n".join(parts)


def _input_text(value: Any) -> str:
    """The text of what an app gives as input: a string, or a list of user messages."""
    if isinstance(value, str):
        return value
    return "\n".join(t for t in (_text(_get(m, "content")) for m in value or []) if t)


def _seconds(value: Any) -> int | None:
    return int(value * 1_000_000_000) if isinstance(value, (int, float)) and value > 0 else None


class _Turn:
    def __init__(self, interaction: Interaction):
        self.interaction = interaction
        self.answer = ""
        self.commentary = ""
        self.started: dict[str, int] = {}                       # item id -> when it was first seen
        self.calls: dict[str, tuple[str, Any, int]] = {}        # function call id -> name, arguments, start
        self.answered: set[str] = set()                         # function calls whose result is recorded


class _Stream:
    """For a stream that is not the client's usual kind: shows each event to the recorder."""

    def __init__(self, inner: Any, see: Any):
        self._inner, self._see, self._iterator = inner, see, None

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


def _watched(stream: Any, see: Any) -> Any:
    """`stream`, showing each event to `see` before the app gets it.

    The client's stream keeps its events in one iterator, which everything that reads the
    stream goes through (iteration, `get_final_result`, the `sessions.stream` helper). That
    iterator is replaced, so the app gets the object it always got.
    """
    original = getattr(stream, "_iterator", None)
    if original is None:
        return _Stream(stream, see)

    def events() -> Any:
        for event in original:
            see(event)
            yield event

    stream._iterator = events()
    return stream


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
        self._session_of: dict[str, str] = {}                   # turn id -> session id
        self._inputs: dict[str, str] = {}                       # session id -> input not yet in a turn
        self._models: dict[str, str] = {}
        self._done: dict[str, None] = {}                        # turns already finished
        self._unsent = ""                                       # input given before the session had an id

    # --- what the app sends ---

    def session(self, session: Any) -> None:
        session_id, model = _get(session, "id"), _get(_get(session, "agent"), "model")
        if isinstance(session_id, str) and isinstance(model, str):
            self._models[session_id] = model
        if isinstance(session_id, str) and self._unsent:
            self._inputs[session_id], self._unsent = self._unsent, ""

    def creating(self, kwargs: dict[str, Any]) -> None:
        text = _input_text(kwargs.get("input"))
        if text:
            self._unsent = text

    def sent(self, session_id: str, events: Any) -> None:
        for event in events or []:
            kind = _get(event, "type")
            if kind == "agent.session.input.message":
                text = _input_text(_get(event, "input"))
                if text:
                    held = self._inputs.get(session_id)
                    self._inputs[session_id] = f"{held}\n{text}" if held else text
            elif kind == "agent.session.input.tool_result":
                turn = self._turns.get(_get(event, "turn_id") or "")
                if turn is not None:
                    output = _get(event, "output")
                    self._result(turn, _get(event, "call_id"), _text(output) if output is not None else "",
                                 failed=_get(event, "success") is False)

    # --- what the stream shows ---

    def saw(self, event: Any) -> None:
        try:
            self._saw(event)
        except Exception:
            log.debug("could not record a session event", exc_info=True)

    def _saw(self, event: Any) -> None:
        kind = _get(event, "type")
        if not isinstance(kind, str):
            return
        session = _get(event, "session")
        if session is not None:                                  # created, idle, requires_action, ...
            self.session(session)
            return
        item = _get(event, "item")
        turn_id = _get(event, "turn_id") or _get(item, "turn_id")
        session_id = _get(event, "session_id") or self._session_of.get(turn_id or "", "")
        if kind == "error":
            error = _get(event, "error")
            for open_id, open_session in list(self._session_of.items()):
                if open_session == session_id and open_id in self._turns:
                    self._turns[open_id].interaction.set_property(
                        "error", str(_get(error, "message") or _get(error, "type") or "error")[:2000])
            return
        if not turn_id or turn_id in self._done:
            return
        turn = self._turn(turn_id, session_id, _get(event, "turn"))
        if turn is None:
            return
        if kind == "agent.session.turn.item.added" and _get(item, "id"):
            turn.started.setdefault(_get(item, "id"), time.time_ns())
        if kind in ("agent.session.turn.item.added", "agent.session.turn.item.done"):
            self._item(turn, item, kind.endswith(".done"))
        elif kind in TURN_ENDS:
            self._finish(turn_id, TURN_ENDS[kind], _get(event, "turn"), _get(event, "usage"))

    def _turn(self, turn_id: str, session_id: str, described: Any) -> _Turn | None:
        with self._lock:
            turn = self._turns.get(turn_id)
            if turn is not None:
                return turn
            subagent = _get(described, "subagent_id")
            properties = {**self._properties, "openai.session.id": session_id, "openai.turn.id": turn_id}
            text = None
            if subagent:
                properties["openai.subagent.id"] = subagent     # its prompt came from another agent
            else:
                text = self._inputs.pop(session_id, None)
            interaction = self._um.begin(self._user_id, self._event, input=text,
                                         convo_id=self._convo_id or session_id or None,
                                         model=self._models.get(session_id), properties=properties)
            interaction._leave()                                 # the turn is not this thread's current one
            turn = self._turns[turn_id] = _Turn(interaction)
            self._session_of[turn_id] = session_id
            return turn

    def _item(self, turn: _Turn, item: Any, done: bool) -> None:
        kind, item_id = _get(item, "type"), _get(item, "id") or ""
        now = time.time_ns()
        start = turn.started.get(item_id, now)
        failed = _get(item, "status") in ("failed", "incomplete")
        if kind == "function_call_output":                       # arrives as an item of its own
            output = _get(item, "output")
            self._result(turn, _get(item, "call_id"), _text(output) if output is not None else "",
                         failed=failed or bool(_get(item, "error")), error=_get(item, "error") or "")
            return
        if kind == "function_call":                              # shown when added and again when done
            call_id = _get(item, "call_id") or item_id
            if call_id not in turn.answered:
                turn.calls[call_id] = (_get(item, "name") or "function", _plain(_get(item, "arguments")),
                                       turn.calls[call_id][2] if call_id in turn.calls else start)
            return
        if not done:
            return
        if kind == "message":
            if _get(item, "role") == "assistant":
                text = _text(_get(item, "content"))
                if _get(item, "phase") == "commentary":
                    turn.commentary = text or turn.commentary
                else:
                    turn.answer = text or turn.answer
        elif kind == "mcp_call":
            error = _get(item, "error")
            name = f"{_get(item, 'server_label')}.{_get(item, 'name')}" if _get(item, "server_label") else _get(item, "name")
            self._span(turn, "tool", name or "mcp_call", start, now, {"openai.tool.type": kind},
                       _plain(_get(item, "arguments")), _plain(_get(item, "output")),
                       error=(self._words(error) or "the call failed") if (error or failed) else "")
        elif kind == "command_execution":
            took = _get(item, "duration_ms")
            if isinstance(took, (int, float)) and took >= 0:
                start = now - int(took * 1_000_000)
            code = _get(item, "exit_code")
            bad = failed or (isinstance(code, int) and code != 0)
            attributes = {"openai.tool.type": kind}
            if isinstance(code, int):
                attributes["openai.command.exit_code"] = code
            self._span(turn, "tool", "command_execution", start, now, attributes, _get(item, "command"),
                       _get(item, "output"), error=f"exit code {code}" if bad else "")
        elif kind == "web_search_call":
            self._span(turn, "tool", "web_search", start, now, {"openai.tool.type": kind},
                       _plain(_get(item, "action")), None, error="the search failed" if failed else "")
        elif isinstance(kind, str) and kind.endswith("_call"):   # sub-agent operations, computer use
            detail = _plain(item)
            if isinstance(detail, dict):
                detail = {k: v for k, v in detail.items() if k not in ("id", "turn_id", "type", "status", "output")}
            self._span(turn, "tool", kind[:-5], start, now, {"openai.tool.type": kind}, detail or None, None,
                       error="the call failed" if failed else "")

    @staticmethod
    def _words(value: Any) -> str:
        value = _plain(value)
        return value if isinstance(value, str) else json.dumps(value, default=str)

    def _result(self, turn: _Turn, call_id: Any, output: str, failed: bool, error: str = "") -> None:
        call = turn.calls.pop(call_id or "", None)
        if call is None:
            return
        turn.answered.add(call_id)
        name, arguments, start = call
        self._span(turn, "tool", name, start, time.time_ns(), {"openai.tool.type": "function_call"},
                   arguments, output, error=(error or output or "the call failed") if failed else "")

    def _span(self, turn: _Turn, kind: str, name: str, start: int | None, end: int | None,
              attributes: dict[str, Any], span_input: Any, output: Any, error: str = "") -> None:
        tracer = turn.interaction._tracer()
        if tracer is None:
            return
        end = end or start
        attributes = {**turn.interaction._attributes(kind, name, span_input), **attributes}
        if output is not None:
            attributes["traceloop.entity.output"] = turn.interaction._clean(output)
        span = tracer.start_span(f"{name}.{kind}", start_time=start or end, attributes=attributes)
        if error:
            span.set_status(Status(StatusCode.ERROR, turn.interaction._clean(error)[:2000]))
        span.end(end_time=end)

    def _finish(self, turn_id: str, status: str, described: Any = None, usage: Any = None) -> None:
        with self._lock:
            turn = self._turns.pop(turn_id, None)
            session_id = self._session_of.pop(turn_id, "")
            self._done[turn_id] = None
            if len(self._done) > MAX_DONE:
                del self._done[next(iter(self._done))]
        if turn is None:
            return
        now = time.time_ns()
        for name, arguments, start in turn.calls.values():
            self._span(turn, "tool", name, start, start, {"openai.tool.type": "function_call"}, arguments,
                       None, error="no result arrived")
        usage = usage or _get(described, "usage")
        model = self._models.get(session_id, "")
        properties = {"openai.turn.status": status}
        failure = _get(described, "error")
        if failure:
            properties["error"] = str(_get(failure, "message") or self._words(failure))[:2000]
        if usage is not None:
            # The service does not show its separate model requests, so the turn's own usage goes
            # on one span that stands for all of them.
            attributes = {
                "gen_ai.operation.name": "chat", "gen_ai.provider.name": "openai",
                "gen_ai.usage.input_tokens": int(_get(usage, "input_tokens") or 0),
                "gen_ai.usage.output_tokens": int(_get(usage, "output_tokens") or 0),
            }
            cached = _get(_get(usage, "input_tokens_details"), "cached_tokens")
            if cached:
                attributes["gen_ai.usage.cache_read.input_tokens"] = int(cached)
            reasoning = _get(_get(usage, "output_tokens_details"), "reasoning_tokens")
            if reasoning:
                attributes["gen_ai.usage.reasoning.output_tokens"] = int(reasoning)
            if model:
                attributes["gen_ai.request.model"] = model
            start = _seconds(_get(described, "started_at")) or _seconds(_get(described, "created_at"))
            self._span(turn, "llm", TURN_SPAN, start or now, _seconds(_get(described, "completed_at")) or now,
                       attributes, None, None, error=properties.get("error", "") if status == "failed" else "")
        turn.interaction.finish(output=turn.answer or turn.commentary or None, model=model or None,
                                properties=properties)

    def close(self) -> None:
        """Finish the turns still open, as they are. Call it when the app stops reading."""
        for turn_id in list(self._turns):
            self._finish(turn_id, "not_finished")


def wrap(client: Any, *, user_id: str, convo_id: str | None = None, event: str = EVENT,
         properties: dict[str, Any] | None = None, um_client: Any = None) -> Recorder:
    """Record the Agents API sessions that `client` (an `openai.OpenAI`) drives.

    Changes `client` in place: `beta.agents.sessions.create` and `retrieve`, and the
    session's `events.create` and `events.stream`, go on working as before and are watched
    (the `sessions.stream` helper uses those two). Returns the recorder, whose `close()`
    finishes any turn that is still open.
    """
    if um_client is None:
        from . import _default
        um_client = _default()
    recorder = Recorder(um_client, user_id, convo_id, event, properties)
    sessions = client.beta.agents.sessions
    events = sessions.events
    create, retrieve, send, stream = sessions.create, sessions.retrieve, events.create, events.stream

    def quietly(action: Any, *args: Any) -> None:
        try:
            action(*args)
        except Exception:
            log.debug("could not record a session call", exc_info=True)

    def watched_create(*args: Any, **kwargs: Any) -> Any:
        quietly(recorder.creating, kwargs)
        result = create(*args, **kwargs)
        if kwargs.get("stream"):
            return _watched(result, recorder.saw)
        quietly(recorder.session, result)
        return result

    def watched_retrieve(*args: Any, **kwargs: Any) -> Any:
        session = retrieve(*args, **kwargs)
        quietly(recorder.session, session)
        return session

    def watched_send(session_id: str, *args: Any, **kwargs: Any) -> Any:
        quietly(recorder.sent, session_id, kwargs.get("events"))
        return send(session_id, *args, **kwargs)

    def watched_stream(*args: Any, **kwargs: Any) -> Any:
        return _watched(stream(*args, **kwargs), recorder.saw)

    sessions.create, sessions.retrieve = watched_create, watched_retrieve
    events.create, events.stream = watched_send, watched_stream
    return recorder
