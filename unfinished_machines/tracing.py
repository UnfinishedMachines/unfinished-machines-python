"""Spans: an OpenTelemetry pipeline that sends to the traces endpoint, and the
link between a span and its event.

A span belongs to an event when it carries the attributes
`traceloop.association.properties.{event_id,user_id,convo_id,event}`. Every
span started while an interaction is current gets them, including spans made
by OpenTelemetry instrumentation libraries.

A model call made outside any interaction belongs to no event. The server makes an event of
every trace that names none, so such a call would become an event of its own. Once the
application sends events itself (`begin`, `resume`, `track_ai`) those calls are not sent; until
then they are held for a short while, and sent only if the application turns out to send none
(`_Outgoing.mode`).
"""

from __future__ import annotations

import base64
import contextvars
import functools
import json
import logging
import re
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.trace import StatusCode

from .redact import redact

log = logging.getLogger("unfinished_machines")

ASSOC = "traceloop.association.properties."
MAX_TEXT = 1_000_000
TRUNCATED = "…[truncated]"       # how a cut text ends: the same mark the server leaves
WHOLE = 1 << 62                  # a limit for `text` that cuts nothing

# The identity of the interaction that is current in this thread or task.
current_identity: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "um_current_identity", default=None
)


# The pipeline (a client's `_Outgoing`) that spans started now belong to: that of the client
# whose interaction is current, or whose own tracer is starting the span.
current_owner: contextvars.ContextVar[Any] = contextvars.ContextVar("um_current_owner",
                                                                    default=None)
# The owner of spans started inside the interaction of a client that does not trace.
NOBODY = object()

# How far the spans started now are moved in time, in nanoseconds: the interaction that is
# current was begun with a `timestamp`, and this is that time less the time `begin` was called.
# A turn that is recorded now and dated two weeks ago has its spans two weeks ago too.
current_shift: contextvars.ContextVar[int] = contextvars.ContextVar("um_current_shift", default=0)


def identity_attributes(identity: dict[str, str]) -> dict[str, str]:
    return {ASSOC + key: value for key, value in identity.items() if value}


def text(value: Any, limit: int = MAX_TEXT) -> str:
    """Any value as a string no longer than `limit`."""
    if not isinstance(value, str):
        try:
            value = json.dumps(value, default=str)
        except (TypeError, ValueError):
            value = str(value)
    if len(value) > limit:
        value = value[: limit - len(TRUNCATED)] + TRUNCATED
    return value


AGENTS_SCOPE = "opentelemetry.instrumentation.openai_agents"
OPENAI_SCOPE = "opentelemetry.instrumentation.openai.v1"
LANGCHAIN_SCOPE = "opentelemetry.instrumentation.langchain"
# Instrumentation of the model clients themselves. A framework that records its
# own model calls (OpenAI Agents, Pydantic AI, Strands, Agno) calls these clients underneath, so
# the client's span of the same call is a copy.
CLIENT_SCOPES = tuple("opentelemetry.instrumentation." + name for name in (
    "openai.", "anthropic", "bedrock", "google_generativeai", "vertexai", "cohere", "mistralai",
    "groq", "together", "ollama"))
MODEL_OPERATIONS = ("chat", "text_completion", "generate_content")

# A client library that makes its own span for each call. When our
# instrumentation of that library is on, the library's span is a duplicate.
OWN_SPANS = {"anthropic": "com.anthropic.sdk.python"}
# The scopes of each model client's spans: those of OpenLLMetry's instrumentation of it and
# those the client library makes itself. A scope is one of these names, or one of them
# followed by a dot and more (`….openai.v1`, `com.anthropic.sdk.python.bedrock`).
MODEL_CLIENTS: dict[str, tuple[str, ...]] = {
    name: ("opentelemetry.instrumentation." + name,)
    for name in ("openai", "anthropic", "bedrock", "google_generativeai", "vertexai", "cohere",
                 "mistralai", "groq", "together", "ollama")}
for _name, _scope in OWN_SPANS.items():
    MODEL_CLIENTS[_name] += (_scope,)


def _under(scope: str, base: str) -> bool:
    return scope == base or scope.startswith(base + ".")


@functools.lru_cache(maxsize=512)
def model_client(scope: str) -> str | None:
    """The model client that made a span of this scope ("openai", "anthropic", ...), if one did."""
    for name, bases in MODEL_CLIENTS.items():
        if any(_under(scope, base) for base in bases):
            return name
    return None


def _model_call(attributes: Any) -> bool:
    """True for a span that says it is a model call, whoever made it."""
    attributes = attributes or {}
    return (attributes.get("gen_ai.operation.name") in MODEL_OPERATIONS
            or attributes.get("openinference.span.kind") == "LLM"
            or "llm.request.type" in attributes)


class _Associate(SpanProcessor):
    def __init__(self) -> None:
        # Span IDs of model-client spans that copy a call a framework has
        # recorded itself, newest last. They are left out when spans are sent.
        self.copies: dict[int, None] = {}

    def on_start(self, span, parent_context=None) -> None:
        scope = getattr(span.instrumentation_scope, "name", "")
        if scope.startswith(CLIENT_SCOPES) and self._copies_parent(span, parent_context):
            self.copies[span.context.span_id] = None
            while len(self.copies) > 10_000:
                self.copies.pop(next(iter(self.copies)))
        identity = current_identity.get()
        if identity:
            for key, value in identity_attributes(identity).items():
                span.set_attribute(key, value)

    @staticmethod
    def _copies_parent(span, parent_context) -> bool:
        """True if the span's parent is a framework's own span of the same model call."""
        try:
            parent = trace.get_current_span(parent_context)
            parent_scope = getattr(getattr(parent, "instrumentation_scope", None), "name", "")
            if not parent_scope or parent_scope.startswith(CLIENT_SCOPES):
                return False
            if parent_scope == AGENTS_SCOPE:
                # On Chat Completions the Agents instrumentation's span has no tokens;
                # the client's `openai.chat` span inside it does, so that one is kept.
                return parent.name == "openai.response" and span.name == "openai.response"
            attributes = getattr(parent, "attributes", None) or {}
            return (attributes.get("gen_ai.operation.name") in MODEL_OPERATIONS
                    or attributes.get("openinference.span.kind") == "LLM"
                    # LangChain's span of a model call: `ChatOpenAI.chat`.
                    or (parent_scope == LANGCHAIN_SCOPE
                        and parent.name.endswith((".chat", ".completion"))))
        except Exception:  # noqa: BLE001
            return False


# Attributes that identify rather than describe, left alone by redaction.
KEEP = (ASSOC, "gen_ai.request.model", "gen_ai.response.model", "gen_ai.operation.name",
        "gen_ai.tool.name", "gen_ai.provider.name", "gen_ai.system", "gen_ai.response.id",
        "traceloop.span.kind", "traceloop.entity.name", "user.id", "enduser.id", "session.id",
        "gen_ai.conversation.id")


def _redacted(value: Any) -> Any:
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, (list, tuple)):
        return type(value)(redact(v) if isinstance(v, str) else v for v in value)
    return value


def _redact_attributes(attributes: Any) -> dict[str, Any]:
    return {key: value if key.startswith(KEEP) else _redacted(value)
            for key, value in (attributes or {}).items()}


# LangChain agents built from middleware (Deep Agents has a dozen) make a span, often two,
# for every hook of every middleware around every model call: a hundred spans in a short
# run, nearly all of them empty. A hook's span is kept only if it failed or has spans inside.
_HOOK = re.compile(r"^(execute_task )?\w+\.(before|after)_(agent|model)$")
_HOOK_SCOPE = "opentelemetry.instrumentation.langchain"
_MAX_PARENTS = 20_000

# What a pipeline knows of its application (`_Outgoing.mode`).
UNDECIDED = "undecided"          # nothing yet: a model call outside any turn is held
EVENTS = "events"                # it sends events itself: such a call is not sent
TRACES = "traces"                # it sends none: such a call is sent, and its trace is its event
HOLD_SECONDS = 60.0              # how long the first such call is held before TRACES is decided
MAX_HELD = 500                   # or this many of them


class _Gone(Exception):
    """The mask failed on a value that cannot be left out: the span's name."""


class _Outgoing(SpanProcessor):
    """The last step before a span is queued, as it ends.

    It drops spans from scopes in `drop` (a client library's own span for a call that an
    instrumentation package already records), the spans of model clients that `clients`
    leaves out (`instrument=False`, or a list without them), copies of a model call a
    framework has recorded itself, empty middleware hooks, and, once the application sends
    events itself, model calls made outside any turn (`mode`). It moves the spans of a turn
    that was begun with a `timestamp` by as much as the turn was moved. It passes every
    span, whoever made it, through the mask and, when asked, redaction: the name, the
    attributes, the events, the links, the status message and the resource. Then it hands
    the span, as OTLP/JSON, to `send`, which puts it on the client's queue: spans are kept,
    retried and given up on by the same rules as events.

    Nothing here raises into the code that ended the span. If masking or redaction fails
    on something that cannot be left out, the span is dropped and counted: text that was
    not masked never leaves the process.
    """

    def __init__(self, send: Callable[[dict[str, Any]], None], lose: Callable[[], None],
                 redact_pii: bool, mask: Callable[[Any], Any] | None = None):
        self._send = send
        self._lose = lose
        self._redact = redact_pii
        self._mask = mask
        self.on = True
        self.drop: set[str] = set()
        # The model clients whose calls are recorded: None for all of them (`instrument=True`).
        self.clients: set[str] | None = None
        self.copies: dict[int, None] = {}
        self._parents: dict[int, None] = {}      # ids that a span we kept names as its parent
        self._lock = threading.Lock()            # spans end on many threads
        self._resource: tuple[Any, dict[str, Any]] | None = None
        self._others: dict[int, None] = {}       # ids of live spans that another client owns
        self._shifts: dict[int, int] = {}        # live spans that are moved in time, and how far
        # Live spans of a model client's trace that began outside any turn: the call and
        # whatever the client made inside it.
        self._bare: dict[int, None] = {}
        self.mode = UNDECIDED
        self._held: list[dict[str, Any]] = []    # model calls outside any turn, while UNDECIDED
        self._timer: threading.Timer | None = None

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        """Note a span that another client owns. Every client's pipeline sees every span of
        the process's provider, but a span started inside one client's interaction, by that
        client's own tracer, or inside a span that client owns, is sent by that client alone,
        cleaned as that client was told to clean it. A span no client owns goes to them all.

        Note also how far the span is moved in time, and whether it is a model client's
        span outside any turn."""
        owner = current_owner.get()
        with self._lock:
            try:
                self._note(span)
            except Exception:  # noqa: BLE001
                log.debug("could not note a span as it started", exc_info=True)
            if owner is None:
                parent = span.parent
                if parent is None or parent.span_id not in self._others:
                    return
            elif owner is self:
                return
            self._others[span.context.span_id] = None
            if len(self._others) > _MAX_PARENTS:
                del self._others[next(iter(self._others))]

    def _note(self, span: Any) -> None:
        """Holds `_lock`."""
        span_id, parent = span.context.span_id, span.parent
        # A span started in another thread inside a span of the turn is moved as its parent is.
        shift = current_shift.get() or (self._shifts.get(parent.span_id, 0) if parent else 0)
        if shift:
            self._shifts[span_id] = shift
            if len(self._shifts) > _MAX_PARENTS:
                del self._shifts[next(iter(self._shifts))]
        if current_identity.get() is not None:
            return                               # in a turn
        if parent is None:
            scope = getattr(span.instrumentation_scope, "name", "") or ""
            bare = model_client(scope) is not None
        else:
            bare = parent.span_id in self._bare
        if bare:
            self._bare[span_id] = None
            if len(self._bare) > _MAX_PARENTS:
                del self._bare[next(iter(self._bare))]

    def _kept(self, span: Any) -> bool:
        """Whether to send the span. Spans arrive in the order they ended: children first.
        Holds `_lock`."""
        if self._others.pop(span.context.span_id, False) is None:
            return False                         # another client's
        scope = getattr(span.instrumentation_scope, "name", "") or ""
        client = model_client(scope)
        if client is not None and self.clients is not None and client not in self.clients:
            return False                         # a model client whose calls are not recorded
        if (_HOOK.match(span.name)
                and getattr(span.instrumentation_scope, "name", "") == _HOOK_SCOPE
                and span.status.status_code is not StatusCode.ERROR
                and span.context.span_id not in self._parents):
            return False
        if span.parent is not None:
            self._parents[span.parent.span_id] = None
            if len(self._parents) > _MAX_PARENTS:
                del self._parents[next(iter(self._parents))]
        if span.context.span_id in self.copies:
            return False
        return not any(_under(scope, base) for base in self.drop)

    @staticmethod
    def _alone(span: Any) -> bool:
        """True for a model call, whoever made its span, that is inside no turn and no
        other span: its trace would be an event of its own."""
        attributes = span.attributes or {}
        return (span.parent is None and ASSOC + "event_id" not in attributes
                and _model_call(attributes))

    def on_end(self, span: ReadableSpan) -> None:
        if not self.on:
            return
        try:
            with self._lock:
                span_id = span.context.span_id
                shift = self._shifts.pop(span_id, 0)
                bare = self._bare.pop(span_id, False) is None
                if not self._kept(span):
                    return
                bare = bare or self._alone(span)
                if bare and self.mode == EVENTS:
                    return               # not the application's turn, and so not an event
            out = self._otlp(span, shift)
        except _Gone:
            log.error("the mask raised an error on a span's name; the span is dropped")
            self._lose()
            return
        except Exception:  # noqa: BLE001
            log.error("a span could not be masked, redacted or written; it is dropped")
            self._lose()
            return
        if bare and self._hold(out):
            return
        self._pass(out)

    def _pass(self, out: dict[str, Any]) -> None:
        try:
            self._send(out)
        except Exception:  # noqa: BLE001
            log.debug("a span could not be queued", exc_info=True)

    # --- model calls outside any turn ---

    def _hold(self, out: dict[str, Any]) -> bool:
        """Keep a model call made outside any turn until it is known whether the application
        sends events itself. False if it is known that it does not: the span is sent."""
        full = False
        with self._lock:
            if self.mode == TRACES:
                return False
            if self.mode == UNDECIDED:
                self._held.append(out)
                full = len(self._held) > MAX_HELD
                if self._timer is None and not full:
                    self._timer = threading.Timer(HOLD_SECONDS, self.release,
                                                  kwargs={"decide": True})
                    self._timer.daemon = True
                    self._timer.name = "um-held-spans"
                    self._timer.start()
        if full:
            self.release(decide=True)
        return True

    def sends_events(self) -> None:
        """The application sends events itself: a model call outside any turn is none of
        them, and is not sent from now on. Those held are let go."""
        if self.mode == EVENTS:
            return
        with self._lock:
            self.mode = EVENTS
            self._held = []
            timer, self._timer = self._timer, None
        if timer is not None:
            timer.cancel()

    def release(self, decide: bool = False) -> None:
        """Send the model calls that are held: at a flush, and with `decide` once they have
        been held long enough, or are many enough, to say that this application sends no
        events itself. From then on they are sent as they end."""
        with self._lock:
            if self.mode != UNDECIDED:
                return
            held, self._held = self._held, []
            timer = None
            if decide:
                self.mode = TRACES
                timer, self._timer = self._timer, None
        if timer is not None:
            timer.cancel()
        for out in held:
            self._pass(out)

    # --- what is sent ---

    def _clean(self, value: str, masked: bool = False) -> Any:
        """A string through the mask, then redaction. `_LEFT_OUT` if the mask raised."""
        if self._mask is not None and not masked:
            try:
                value = self._mask(value)
            except Exception:  # noqa: BLE001
                log.error("the mask raised an error; the field is left out")
                return _LEFT_OUT
            if value is None:
                return _LEFT_OUT
            if not isinstance(value, (str, bool, int, float)):
                value = text(value)
        if self._redact and isinstance(value, str):
            value = redact(value)
        return value

    def _value(self, value: Any, masked: bool = False) -> Any:
        if isinstance(value, str):
            return self._clean(value, masked)
        if isinstance(value, (list, tuple)):
            out = []
            for item in value:
                item = self._clean(item, masked) if isinstance(item, str) else item
                if item is _LEFT_OUT:
                    return _LEFT_OUT
                out.append(item)
            return out
        return value

    def _attributes(self, attributes: Any, own: bool = False) -> list[dict[str, Any]]:
        out = []
        for key, value in (attributes or {}).items():
            if not key.startswith(KEEP):
                # The input and output of our own `tool` and `task` spans were masked when they
                # were recorded, from the value the application gave.
                value = self._value(value, own and key in _OWN_CLEANED)
                if value is _LEFT_OUT:
                    continue
            out.append({"key": str(key), "value": _any(value)})
        return out

    def _otlp(self, span: ReadableSpan, shift: int = 0) -> dict[str, Any]:
        """The span as one OTLP/JSON `resourceSpans` entry, its times moved by `shift`."""
        name = self._clean(span.name)
        if name is _LEFT_OUT:
            raise _Gone()
        scope = span.instrumentation_scope
        own = getattr(scope, "name", "") == OWN_SCOPE
        out: dict[str, Any] = {
            "traceId": format(span.context.trace_id, "032x"),
            "spanId": format(span.context.span_id, "016x"),
            "name": name if isinstance(name, str) else str(name),
            "kind": span.kind.value + 1,             # OTLP counts from UNSPECIFIED = 0
            "startTimeUnixNano": str(max(0, (span.start_time or 0) + shift)),
            "endTimeUnixNano": str(max(0, (span.end_time or span.start_time or 0) + shift)),
            "attributes": self._attributes(span.attributes, own),
        }
        if span.parent is not None:
            out["parentSpanId"] = format(span.parent.span_id, "016x")
        state = span.context.trace_state
        if state:
            out["traceState"] = state.to_header()
        if span.events:
            events = []
            for event in span.events:
                event_name = self._clean(event.name)
                events.append({"timeUnixNano": str(max(0, (event.timestamp or 0) + shift)),
                               "name": event_name if isinstance(event_name, str) else "",
                               "attributes": self._attributes(event.attributes)})
            out["events"] = events
        if span.links:
            out["links"] = [{"traceId": format(link.context.trace_id, "032x"),
                             "spanId": format(link.context.span_id, "016x"),
                             "attributes": self._attributes(link.attributes)}
                            for link in span.links]
        status: dict[str, Any] = {"code": span.status.status_code.value}
        if span.status.description:
            message = self._clean(span.status.description)
            if isinstance(message, str):
                status["message"] = message
        out["status"] = status
        scope_out: dict[str, Any] = {"name": getattr(scope, "name", "") or ""}
        if getattr(scope, "version", None):
            scope_out["version"] = scope.version
        return {"resource": self._resource_of(span.resource),
                "scopeSpans": [{"scope": scope_out, "spans": [out]}]}

    def _resource_of(self, resource: Any) -> dict[str, Any]:
        """The resource, cleaned once: a provider has one for all its spans."""
        cached = self._resource
        if cached is not None and cached[0] is resource:
            return cached[1]
        out = {"attributes": self._attributes(getattr(resource, "attributes", None))}
        self._resource = (resource, out)
        return out

    def shutdown(self) -> None:
        self.on = False
        with self._lock:
            timer, self._timer = self._timer, None
        if timer is not None:
            timer.cancel()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


_LEFT_OUT = object()
OWN_SCOPE = "unfinished_machines"
_OWN_CLEANED = ("traceloop.entity.input", "traceloop.entity.output")


def _any(value: Any) -> dict[str, Any]:
    """An attribute value as an OTLP/JSON AnyValue."""
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, str):
        return {"stringValue": value}
    if isinstance(value, (bytes, bytearray)):
        return {"bytesValue": base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, (list, tuple)):
        return {"arrayValue": {"values": [_any(v) for v in value]}}
    if isinstance(value, dict):
        return {"kvlistValue": {"values": [{"key": str(k), "value": _any(v)}
                                           for k, v in value.items()]}}
    return {"stringValue": str(value)}


class _OwnTracer:
    """Our tracer, for one client: the spans it starts belong to that client alone."""

    def __init__(self, tracer: Any, owner: Any):
        self._tracer = tracer
        self._owner = owner

    def start_span(self, *args: Any, shift: int = 0, **kwargs: Any) -> Any:
        """`shift`: how far the turn the span belongs to is moved in time. The turn gives it
        here because it may not be current where its span is started (another thread)."""
        token = current_owner.set(self._owner)
        moved = current_shift.set(shift) if shift else None
        try:
            return self._tracer.start_span(*args, **kwargs)
        finally:
            current_owner.reset(token)
            if moved is not None:
                current_shift.reset(moved)

    @contextmanager
    def start_as_current_span(self, name: str, *, record_exception: bool = True,
                              set_status_on_exception: bool = True, end_on_exit: bool = True,
                              shift: int = 0, **kwargs: Any) -> Iterator[Any]:
        span = self.start_span(name, shift=shift, **kwargs)
        with trace.use_span(span, end_on_exit=end_on_exit, record_exception=record_exception,
                            set_status_on_exception=set_status_on_exception) as current:
            yield current


# OpenLLMetry instrumentation packages we turn on when they are installed.
INSTRUMENTORS = {
    "openai": ("opentelemetry.instrumentation.openai", "OpenAIInstrumentor"),
    "anthropic": ("opentelemetry.instrumentation.anthropic", "AnthropicInstrumentor"),
    "bedrock": ("opentelemetry.instrumentation.bedrock", "BedrockInstrumentor"),
    "google_generativeai": ("opentelemetry.instrumentation.google_generativeai",
                            "GoogleGenerativeAiInstrumentor"),
    "vertexai": ("opentelemetry.instrumentation.vertexai", "VertexAIInstrumentor"),
    "cohere": ("opentelemetry.instrumentation.cohere", "CohereInstrumentor"),
    "mistralai": ("opentelemetry.instrumentation.mistralai", "MistralAiInstrumentor"),
    "groq": ("opentelemetry.instrumentation.groq", "GroqInstrumentor"),
    "together": ("opentelemetry.instrumentation.together", "TogetherAiInstrumentor"),
    "ollama": ("opentelemetry.instrumentation.ollama", "OllamaInstrumentor"),
    "langchain": ("opentelemetry.instrumentation.langchain", "LangchainInstrumentor"),
    "openai_agents": ("opentelemetry.instrumentation.openai_agents", "OpenAIAgentsInstrumentor"),
    "llamaindex": ("opentelemetry.instrumentation.llamaindex", "LlamaIndexInstrumentor"),
}


class Tracing:
    """Owns the span pipeline for one client. Spans go on the client's own queue (`send`)."""

    def __init__(self, send: Callable[[dict[str, Any]], None], lose: Callable[[], None],
                 service_name: str | None, redact_pii: bool = False,
                 mask: Callable[[Any], Any] | None = None):
        self._outgoing = _Outgoing(send, lose, redact_pii, mask)
        provider = trace.get_tracer_provider()
        if not isinstance(provider, TracerProvider):
            attributes = {"service.name": service_name} if service_name else {}
            provider = TracerProvider(resource=Resource.create(attributes))
            trace.set_tracer_provider(provider)
        # An application that already runs OpenTelemetry keeps its own pipeline;
        # ours is added beside it.
        associate = _Associate()
        self._outgoing.copies = associate.copies
        provider.add_span_processor(associate)
        provider.add_span_processor(self._outgoing)
        self.tracer = _OwnTracer(provider.get_tracer(OWN_SCOPE), self._outgoing)
        self.provider = provider
        self.instrumented: list[str] = []

    @property
    def owner(self) -> Any:
        """What `current_owner` is while this client's interaction is current."""
        return self._outgoing

    def record(self, only: Any) -> None:
        """The model clients whose calls are recorded: all of them (None), or those named.
        The calls of the others are not sent, whatever made their spans: instrumentation that
        another client of this process turned on, or the client library itself."""
        self._outgoing.clients = None if only is None else {str(name) for name in only}

    def sends_events(self) -> None:
        self._outgoing.sends_events()

    def release(self) -> None:
        self._outgoing.release()

    def instrument(self, only: Any = None) -> list[str]:
        """Turn on the installed model-client instrumentation. Returns the names
        turned on. `only` limits it to a list of names."""
        import importlib

        for name, (module, cls) in INSTRUMENTORS.items():
            if only is not None and name not in only:
                continue
            try:
                instrumentor = getattr(importlib.import_module(module), cls)()
            except ImportError:
                continue                       # not installed
            except Exception:
                log.debug("could not load instrumentation for %s", name, exc_info=True)
                continue
            try:
                if not instrumentor.is_instrumented_by_opentelemetry:
                    instrumentor.instrument(tracer_provider=self.provider)
                self.instrumented.append(name)
                if name in OWN_SPANS:
                    self._outgoing.drop.add(OWN_SPANS[name])
            except Exception:
                log.warning("could not instrument %s; its calls are not traced", name,
                            exc_info=True)
        return self.instrumented

    def shutdown(self) -> None:
        """Take no more spans. The provider keeps the processor: OpenTelemetry has no way
        to remove one."""
        self._outgoing.shutdown()

    def after_fork(self) -> None:
        # What the parent holds is the parent's to send, and its timer is not in the child.
        self._outgoing._lock = threading.Lock()
        self._outgoing._held, self._outgoing._timer = [], None
