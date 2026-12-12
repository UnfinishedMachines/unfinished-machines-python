"""One turn of an agent: opened by `begin`, closed by `finish`."""

from __future__ import annotations

import contextvars
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from .redact import redact
from .tracing import (
    NOBODY,
    current_identity,
    current_owner,
    current_shift,
    identity_attributes,
    text,
)

if TYPE_CHECKING:
    from .client import Client

log = logging.getLogger("unfinished_machines")

# The interaction that is current in this thread or task, for the decorators.
current_interaction: contextvars.ContextVar[Interaction | None] = contextvars.ContextVar(
    "um_current_interaction", default=None
)


class ToolCall:
    """A tool call in progress. Set its output before the block ends."""

    def __init__(self, span: Any, clean: Any = text):
        self._span = span
        self._clean = clean

    def set_output(self, output: Any) -> None:
        if self._span is not None:
            try:
                self._span.set_attribute("traceloop.entity.output", self._clean(output))
            except Exception:
                log.debug("could not record a tool output", exc_info=True)


class Interaction:
    """With no client it does nothing, so a failed `begin` costs the application nothing."""

    def __init__(self, client: Client | None, event_id: str, identity: dict[str, str],
                 shift: int = 0):
        self._client = client
        self.event_id = event_id
        self._identity = identity
        # Nanoseconds from the moment of `begin` to the `timestamp` it was given: the turn's
        # spans are moved by as much (tracing.current_shift).
        self._shift = shift
        self._token = None
        self._finished = False

    # --- context ---

    def _enter(self) -> None:
        self._token = current_identity.set(self._identity)
        self._current_token = current_interaction.set(self)
        # Spans started while it is current are its client's alone; with a client that does not
        # trace, nobody's.
        tracing = self._client._tracing if self._client is not None else None
        self._owner_token = current_owner.set(
            tracing.owner if tracing is not None else NOBODY if self._client is not None else None)
        self._shift_token = current_shift.set(self._shift)

    def _leave(self) -> None:
        if self._token is not None:
            try:
                current_identity.reset(self._token)
            except ValueError:   # finished in another thread or task
                pass
            self._token = None
        if getattr(self, "_current_token", None) is not None:
            try:
                current_interaction.reset(self._current_token)
            except ValueError:
                pass
            self._current_token = None
        if getattr(self, "_owner_token", None) is not None:
            try:
                current_owner.reset(self._owner_token)
            except ValueError:
                pass
            self._owner_token = None
        if getattr(self, "_shift_token", None) is not None:
            try:
                current_shift.reset(self._shift_token)
            except ValueError:
                pass
            self._shift_token = None

    def __enter__(self) -> Interaction:
        return self

    def __exit__(self, exc_type: Any, exc: Any, _tb: Any) -> None:
        if not self._finished:
            if exc is not None:
                self.set_property("error", f"{exc_type.__name__}: {exc}"[:2000])
            self.finish()

    # --- patches ---

    def _send(self, fields: dict[str, Any], pending: bool, urgent: bool = True) -> None:
        if self._client is None:
            return
        try:
            from .client import _prune

            # A long input or output is cut by the client when the patch is queued, which
            # marks the event as cut and, with uploads on, uploads the whole text.
            patch = _prune(fields)
            if "user_id" in fields and pending:   # the opening patch
                patch["properties"] = self._client._with_context(patch.get("properties"))
            patch["event_id"] = self.event_id
            patch["is_pending"] = pending
            patch["sent_at"] = self._client._next_sent_at()
            self._client._enqueue("partial", patch, urgent=urgent)
        except Exception:
            log.warning("could not record an update to event %s", self.event_id, exc_info=True)

    def set_input(self, input: str) -> None:
        self._send({"ai_data": {"input": input}}, True, urgent=False)

    def set_model(self, model: str) -> None:
        self._send({"ai_data": {"model": model}}, True, urgent=False)

    def set_property(self, key: str, value: Any) -> None:
        self._send({"properties": {key: value}}, True, urgent=False)

    def set_properties(self, properties: dict[str, Any]) -> None:
        self._send({"properties": properties}, True, urgent=False)

    def add_attachments(self, attachments: list[dict[str, Any]]) -> None:
        self._send({"attachments": attachments}, True, urgent=False)

    def finish(self, output: str | None = None, *, model: str | None = None,
               properties: dict[str, Any] | None = None) -> None:
        """Close the event. Call it once, when the turn is over."""
        if self._finished:
            log.warning("finish was called twice on event %s", self.event_id)
        self._finished = True
        self._send({"ai_data": {"output": output, "model": model}, "properties": properties},
                   pending=False)
        self._leave()

    # --- spans ---

    def _clean(self, value: Any) -> str:
        """A span's input or output as text, redacted if the client redacts. The mask sees
        the value as the application gave it; the rest of the span is masked when it is
        queued (tracing._Outgoing)."""
        if self._client is not None and self._client._mask is not None:
            try:
                value = self._client._mask(value)
            except Exception:  # noqa: BLE001
                log.error("the mask raised an error; the field is left out", exc_info=True)
                return ""
        out = text(value)
        if self._client is not None and self._client._redact:
            out = redact(out)
        return out

    def _attributes(self, kind: str, name: str, input: Any) -> dict[str, Any]:
        attributes: dict[str, Any] = {
            **identity_attributes(self._identity),
            "traceloop.span.kind": kind,
            "traceloop.entity.name": name,
        }
        if input is not None:
            attributes["traceloop.entity.input"] = self._clean(input)
        return attributes

    def _tracer(self) -> Any:
        tracing = self._client._tracing if self._client is not None else None
        return tracing.tracer if tracing is not None else None

    @contextmanager
    def _span(self, kind: str, name: str, input: Any) -> Iterator[ToolCall]:
        tracer = self._tracer()
        if tracer is None:
            yield ToolCall(None)
            return
        try:
            manager = tracer.start_as_current_span(
                f"{name}.{kind}", attributes=self._attributes(kind, name, input),
                record_exception=True, set_status_on_exception=True, shift=self._shift,
            )
        except Exception:
            log.debug("could not start a span", exc_info=True)
            yield ToolCall(None)
            return
        with manager as span:
            yield ToolCall(span, self._clean)

    def tool(self, name: str, input: Any = None) -> Any:
        """`with interaction.tool("search", input=query) as call:` records one tool call.
        An exception inside the block marks the call as failed and is re-raised."""
        return self._span("tool", name, input)

    def task(self, name: str, input: Any = None) -> Any:
        """Like `tool`, for a step that is not a tool call."""
        return self._span("task", name, input)

    def track_tool(self, name: str, *, input: Any = None, output: Any = None,
                   error: str | None = None, duration_ms: float | None = None) -> None:
        """Record a tool call that has already happened."""
        tracer = self._tracer()
        if tracer is None:
            return
        try:
            end = time.time_ns()
            start = end - int((duration_ms or 0) * 1_000_000)
            attributes = self._attributes("tool", name, input)
            if output is not None:
                attributes["traceloop.entity.output"] = self._clean(output)
            span = tracer.start_span(f"{name}.tool", attributes=attributes, start_time=start,
                                     context=trace.set_span_in_context(trace.get_current_span()),
                                     shift=self._shift)
            if error:
                # Masked and redacted when the span is queued, as every span's status is.
                span.set_status(Status(StatusCode.ERROR, str(error)[:2000]))
            span.end(end_time=end)
        except Exception:
            log.debug("could not record a tool call", exc_info=True)

    def track_model_call(self, model: str, *, input: Any = None, output: Any = None,
                         input_tokens: int | None = None, output_tokens: int | None = None,
                         error: str | None = None, duration_ms: float | None = None) -> None:
        """Record a model call that has already happened, when nothing records it for you:
        a client that is not instrumented, or a turn reported after the fact. The token
        counts are what the turn's cost is worked out from."""
        tracer = self._tracer()
        if tracer is None:
            return
        try:
            end = time.time_ns()
            start = end - int((duration_ms or 0) * 1_000_000)
            name = f"chat {model}"
            attributes = self._attributes("llm", name, input)
            attributes.update({"gen_ai.operation.name": "chat", "gen_ai.request.model": str(model)})
            if output is not None:
                attributes["traceloop.entity.output"] = self._clean(output)
            for key, count in (("input", input_tokens), ("output", output_tokens)):
                if isinstance(count, (int, float)) and not isinstance(count, bool) and count >= 0:
                    attributes[f"gen_ai.usage.{key}_tokens"] = int(count)
            span = tracer.start_span(name, attributes=attributes, start_time=start,
                                     context=trace.set_span_in_context(trace.get_current_span()),
                                     shift=self._shift)
            if error:
                span.set_status(Status(StatusCode.ERROR, str(error)[:2000]))
            span.end(end_time=end)
        except Exception:
            log.debug("could not record a model call", exc_info=True)
