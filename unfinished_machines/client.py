"""The client: queues events and sends them from a background thread.

Nothing here raises into the application. A call that cannot be delivered is
logged and counted, and `flush()` reports the count.
"""

from __future__ import annotations

import atexit
import gzip
import hashlib
import json
import logging
import math
import os
import random
import signal
import threading
import time
import uuid
import weakref
import zlib
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit

import requests
from opentelemetry import context as otel_context

from . import __version__
from . import uploads as objects
from .addresses import allowed_url, shown
from .addresses import env_on as _env_on
from .failed import Spill
from .interaction import Interaction
from .redact import redact
from .tracing import MAX_TEXT, Tracing, text

log = logging.getLogger("unfinished_machines")

DEFAULT_ENDPOINT = "https://api.unfinishedmachines.com/v1"
PATHS = {"events": "events/track", "indicators": "indicators/track", "identify": "users/identify",
         "partial": "events/track_partial", "spans": "traces"}
# The server is busy or unreachable (an outage): the request is fine and is kept for later.
LATER_STATUS = {408, 425, 429, 502, 503, 504}
# Refused whatever the body holds: splitting the batch would not help. A redirect is
# refused too: the address is wrong, and the key and the body must not follow it.
REFUSED_STATUS = {401, 403, 404, 405}
LOUD_AFTER = 3                      # refusals in a row before the one louder error
ATTEMPTS = 3
RETRY_WAITS = (0.5, 1.0)            # before each attempt after the first, times a jitter
MAX_RETRY_AFTER = 30.0
ROUNDS = 3                          # rounds of ATTEMPTS a batch gets on a 500 before it is split
MAX_BATCH_BYTES = 4 * 1024 * 1024   # the server reads at most 5 MiB
SPAN_BATCH = 100                    # spans per request
LATE_BUDGET = 5.0                   # one send of items recorded after shutdown
GZIP_OVER = 1024
SEND_BUDGET = 60.0                  # one background pass over the queue never takes longer
MAX_BACKOFF = 30.0
SERVERLESS_ENV = ("AWS_LAMBDA_FUNCTION_NAME", "VERCEL", "FUNCTION_TARGET", "K_SERVICE",
                  "CLOUD_RUN_JOB", "FUNCTIONS_WORKER_RUNTIME")


def serverless() -> bool:
    """True where the process may be frozen or stopped as soon as a request ends."""
    return any(os.environ.get(name) for name in SERVERLESS_ENV)


def backoff(base: float, n: int, cap: float) -> float:
    """Exponential backoff with jitter: between half and all of min(cap, base * 2**n), so that
    clients that failed together do not all try again at the same moment."""
    return random.uniform(0.5, 1.0) * min(cap, base * 2 ** min(n, 30))


def sampled(event_id: str, rate: float) -> bool:
    """The same answer for one event id in every process and every SDK."""
    if rate >= 1.0:
        return True
    if rate <= 0.0:
        return False
    return zlib.crc32(event_id.encode("utf-8", "replace")) / 4294967296.0 < rate


class _Entry:
    """One queued item. `data` is its JSON; a patch keeps its dict so that
    patches for one event can be merged before sending. An item that waits for
    uploads keeps its dict too, with the objects it waits for: its JSON is
    written again once they are settled."""

    __slots__ = ("kind", "item", "data", "size", "tries", "first_fail", "uploads", "failed",
                 "uploading", "group")

    def __init__(self, kind: str, item: dict[str, Any] | None, data: bytes):
        self.kind, self.item, self.data = kind, item, data
        self.size = len(data)
        self.tries = 0
        self.first_fail: float | None = None
        self.uploads: list[objects.Pending] | None = None
        self.failed: list[dict[str, str]] = []
        self.uploading: float | None = None      # when the first of its uploads began
        # Entries kept after a 500 travel with their batch, or alone: never with fresh ones.
        self.group: object | None = None


def _finite(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def encode(item: Any) -> bytes:
    """Strict JSON as UTF-8. NaN and infinity become null and half of a
    surrogate pair becomes "?", since the server can store neither."""
    try:
        out = json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(",", ":"),
                         default=str)
    except ValueError:
        out = json.dumps(_finite(item), ensure_ascii=False, allow_nan=False,
                         separators=(",", ":"), default=str)
    return out.encode("utf-8", "replace")


@dataclass(frozen=True)
class FlushResult:
    """What a flush achieved. Truthy when everything queued before it was delivered."""

    delivered: bool
    pending: int
    dropped: int
    timed_out: bool

    def __bool__(self) -> bool:
        return self.delivered


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _shift(timestamp: Any) -> int:
    """How far a turn begun now with this `timestamp` is from now, in nanoseconds: negative
    for the past. 0 for none, and for one that is not an ISO-8601 time."""
    if not isinstance(timestamp, str) or not timestamp.strip():
        return 0
    value = timestamp.strip()
    if value.endswith(("Z", "z")):
        value = value[:-1] + "+00:00"
    try:
        at = datetime.fromisoformat(value)
        if at.tzinfo is None:
            at = at.replace(tzinfo=timezone.utc)          # as the server reads it
        whole = at - datetime(1970, 1, 1, tzinfo=timezone.utc)
        nanos = (whole.days * 86400 + whole.seconds) * 1_000_000_000 + whole.microseconds * 1000
        return nanos - time.time_ns()
    except (ValueError, OverflowError):
        return 0


def _blank(value: Any) -> bool:
    return not isinstance(value, str) or not value.strip()



def merge_patch(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Two patches for one event as one, with the server's merge rules."""
    out = dict(base)
    for key, value in patch.items():
        if value is None:
            continue
        if key in ("ai_data", "properties") and isinstance(out.get(key), dict):
            out[key] = merge_patch(out[key], value) if key == "properties" else {**out[key], **value}
        elif key == "attachments" and isinstance(out.get(key), list):
            out[key] = out[key] + value
        elif key == objects.FAILED_FLAG and isinstance(out.get(key), list) and isinstance(value, list):
            out[key] = out[key] + value
        elif key == "is_pending":
            out[key] = bool(out.get(key, True)) and bool(value)
        elif key == "timestamp" and key in out:
            continue
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge_patch(out[key], value)
        else:
            out[key] = value
    return out


class Client:
    def __init__(
        self,
        api_key: str | None = None,
        *,
        endpoint: str | None = None,
        project_id: str | None = None,
        tracing: bool = True,
        service_name: str | None = None,
        flush_timeout: float = 10.0,
        max_queue_size: int = 10_000,
        upload_size: int = 10,
        upload_interval: float = 1.0,
        redact_pii: bool = False,
        instrument: bool | list[str] = True,
        max_queue_bytes: int = 64 * 1024 * 1024,
        max_retry_age: float = 300.0,
        mask: Callable[[Any], Any] | None = None,
        sample_rate: float = 1.0,
        immediate: bool | None = None,
        handle_sigterm: bool = True,
        uploads: bool = True,
        upload_threshold: int = objects.UPLOAD_THRESHOLD,
        disabled: bool | None = None,
        allow_http: bool | None = None,
        failed_dir: str | None = None,
    ):
        self._key = (api_key or os.environ.get("UM_WRITE_KEY") or "").strip()
        self._endpoint = (endpoint or os.environ.get("UM_ENDPOINT") or DEFAULT_ENDPOINT).rstrip("/")
        self._allow_http = _env_on("UM_ALLOW_HTTP") if allow_http is None else bool(allow_http)
        self._disabled = _env_on("UM_DISABLED") if disabled is None else bool(disabled)
        self._project = project_id or os.environ.get("UM_PROJECT_ID")
        self._flush_timeout = flush_timeout
        self._max_queue = max_queue_size
        self._upload_size = max(1, upload_size)
        self._interval = upload_interval
        self._redact = redact_pii
        self._max_bytes = max_queue_bytes
        self._max_age = max_retry_age
        self._mask = mask
        self._sample_rate = sample_rate
        self._uploads = bool(uploads)
        self._threshold = max(1, int(upload_threshold))
        self._uploaded: OrderedDict[str, None] = OrderedDict()   # object ids this client has sent
        self._uploads_paused = 0.0             # no upload is tried before this time
        self._paused_reason = "failed"
        self._upload_failures = 0              # pauses for failed uploads since one last worked
        self._noted: dict[str, float] = {}     # when each cause of a lost attachment was last logged
        # Where a process is frozen between requests, waiting a second to batch loses data.
        self._immediate = serverless() if immediate is None else immediate
        self.enabled = bool(self._key) and not self._disabled
        self._spill = Spill.from_env(failed_dir)

        self._queue: deque[_Entry] = deque()
        self._queued_bytes = 0
        self._inflight = 0
        self._fails = 0
        self._down = False
        self._seq = 0
        self._drop_logged = 0.0
        self._lock = threading.Lock()          # guards the queue and counters
        self._send_lock = threading.Lock()     # one sender at a time, so order holds
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._dropped = 0
        self._closed = False
        self._pause_until = 0.0
        self._refusals = 0                     # refused requests in a row
        self._late_thread: threading.Thread | None = None
        self._noted_address = False
        self._session = requests.Session()
        self._tracing: Tracing | None = None

        if self._disabled:
            log.info("disabled (UM_DISABLED or disabled=True): nothing will be sent")
            return
        if not self.enabled:
            log.warning("no write key (api_key or UM_WRITE_KEY): nothing will be sent")
            return
        if not allowed_url(self._endpoint, self._allow_http):
            # The key would cross the network in the clear. Never raised: the app goes on.
            log.error("the endpoint %s is not https and its host is not local, so nothing will "
                      "be sent. Use https, or set UM_ALLOW_HTTP=1 if this network is private",
                      shown(self._endpoint))
            self.enabled = False
            return
        if tracing:
            try:
                ref = weakref.ref(self)
                self._tracing = Tracing(lambda span: (c := ref()) and c._enqueue_span(span),
                                        lambda: (c := ref()) and c._count_lost(1),
                                        service_name, redact_pii, mask)
                # `instrument` says which model clients' calls are recorded. With False none
                # is: not those of instrumentation that something else turned on, and not the
                # spans a client library makes itself.
                if isinstance(instrument, (list, tuple, set, frozenset)):
                    only = list(instrument)
                else:
                    only = None if instrument else []
                self._tracing.record(only)
                if instrument:
                    self._tracing.instrument(only)
            except Exception:
                log.warning("tracing could not start; events are still sent", exc_info=True)
        if hasattr(os, "register_at_fork"):
            ref = weakref.ref(self)
            os.register_at_fork(after_in_child=lambda: (c := ref()) and c._after_fork())
        atexit.register(self._atexit)
        if handle_sigterm:
            _on_sigterm(self)

    # --- what the application calls ---

    def begin(self, user_id: str, event: str, *, input: str | None = None,
              event_id: str | None = None, convo_id: str | None = None, model: str | None = None,
              properties: dict[str, Any] | None = None,
              attachments: list[dict[str, Any]] | None = None,
              feature_flags: dict[str, Any] | None = None,
              timestamp: str | None = None) -> Interaction:
        """Open an event for one turn. Close it with `finish()`. The spans started before
        then, in this thread or task, belong to the event: tool calls, tasks and model calls.

        `timestamp` dates the turn, for one that is recorded later than it happened. Its
        spans are moved with it: a model call made a second after `begin` is recorded a
        second after `timestamp`."""
        try:
            self._sends_events()
            if not self.enabled or _blank(user_id) or _blank(event):
                if self.enabled:
                    log.error("begin needs a non-blank user_id and event; this turn is not tracked")
                return Interaction(None, "", {})
            event_id = event_id or str(uuid.uuid4())
            if not sampled(event_id, self._sample_rate):
                return Interaction(None, event_id, {})
            identity = {"event_id": event_id, "user_id": user_id, "event": event,
                        "convo_id": convo_id or ""}
            interaction = Interaction(self, event_id, identity, _shift(timestamp))
            interaction._send({
                "user_id": user_id, "event": event, "timestamp": timestamp or now_iso(),
                "ai_data": {"input": input, "model": model, "convo_id": convo_id},
                "properties": properties, "attachments": attachments,
                "feature_flags": feature_flags,
            }, pending=True)
            interaction._enter()
            return interaction
        except Exception:
            log.warning("begin failed; this turn is not tracked", exc_info=True)
            return Interaction(None, "", {})

    def resume(self, event_id: str, *, user_id: str | None = None, event: str | None = None,
               convo_id: str | None = None) -> Interaction:
        """An interaction for an event that another process began. Sends nothing."""
        self._sends_events()
        if not self.enabled or _blank(event_id):
            return Interaction(None, "", {})
        if not sampled(event_id, self._sample_rate):
            return Interaction(None, event_id, {})
        identity = {"event_id": event_id, "user_id": user_id or "", "event": event or "",
                    "convo_id": convo_id or ""}
        interaction = Interaction(self, event_id, identity)
        interaction._enter()
        return interaction

    def track_ai(self, user_id: str, event: str, *, input: str | None = None,
                 output: str | None = None, event_id: str | None = None,
                 model: str | None = None, convo_id: str | None = None,
                 properties: dict[str, Any] | None = None,
                 attachments: list[dict[str, Any]] | None = None,
                 tool_calls: list[dict[str, Any]] | None = None,
                 feature_flags: dict[str, Any] | None = None,
                 timestamp: str | None = None) -> str | None:
        """Send a complete event in one call. Returns its id.

        The event has no spans, and so no token counts: a model call made before this, outside
        any turn, belongs to no event. To have them, make the calls between `begin` and `finish`
        (`begin` takes a `timestamp` too), or record them with `track_model_call`."""
        try:
            self._sends_events()
            if not self.enabled:
                return None
            if _blank(user_id) or _blank(event) or (_blank(input) and _blank(output)):
                log.error("track_ai needs a user_id, an event and an input or output; not sent")
                return None
            event_id = event_id or str(uuid.uuid4())
            if not sampled(event_id, self._sample_rate):
                return event_id
            self._enqueue("events", _prune({
                "event_id": event_id, "user_id": user_id, "event": event,
                "timestamp": timestamp or now_iso(),
                "ai_data": {"input": self._text(input), "output": self._text(output),
                            "model": model,
                            "convo_id": convo_id, "tool_calls": tool_calls},
                "properties": self._with_context(properties), "attachments": attachments,
                "feature_flags": feature_flags,
            }))
            return event_id
        except Exception:
            log.warning("track_ai failed", exc_info=True)
            return None

    def track_indicator(self, event_id: str, name: str, *, indicator_type: str = "default",
                        sentiment: str | None = None, comment: str | None = None,
                        after: str | None = None, properties: dict[str, Any] | None = None,
                        timestamp: str | None = None) -> None:
        """Attach an indicator to an event: feedback such as a thumbs-down, an edit, or a
        named outcome. `indicator_type` is one of default, feedback, edit, standard."""
        try:
            if not self.enabled:
                return
            if _blank(event_id) or _blank(name):
                log.error("track_indicator needs an event_id and a name; not sent")
                return
            if not sampled(event_id, self._sample_rate):
                return
            props = dict(properties or {})
            if comment is not None:
                props["comment"] = comment
            if after is not None:
                props["after"] = after
            self._enqueue("indicators", _prune({
                "event_id": event_id, "indicator_name": name, "indicator_type": indicator_type,
                "sentiment": sentiment, "properties": props, "timestamp": timestamp or now_iso(),
            }))
        except Exception:
            log.warning("track_indicator failed", exc_info=True)

    def identify(self, user_id: str, traits: dict[str, Any]) -> None:
        """Record facts about a user."""
        try:
            if not self.enabled:
                return
            if _blank(user_id) or not isinstance(traits, dict):
                log.error("identify needs a user_id and a traits dict; not sent")
                return
            self._enqueue("identify", {"user_id": user_id, "traits": traits})
        except Exception:
            log.warning("identify failed", exc_info=True)

    def flush(self, timeout: float | None = None) -> FlushResult:
        """Send everything queued so far. Call it before a short-lived process ends."""
        try:
            return self._flush(self._flush_timeout if timeout is None else timeout)
        except Exception:
            log.warning("flush failed", exc_info=True)
            return FlushResult(False, len(self._queue) + self._inflight, self._take_dropped(),
                               False)

    def shutdown(self, timeout: float | None = None) -> FlushResult:
        """Flush, then stop. Whatever is still unsent after the timeout is dropped (or kept in
        UM_FAILED_DIR). Items recorded later are still sent, by a short-lived thread or at exit."""
        return self._shutdown(timeout, spans=False)

    def _shutdown(self, timeout: float | None, spans: bool) -> FlushResult:
        # `spans`: go on taking spans after this. The SIGTERM handler shuts down while the
        # application may still be winding up its own work; an explicit shutdown means done.
        if not spans and self._tracing:
            self._tracing.release()
            self._tracing.shutdown()
        limit = self._flush_timeout if timeout is None else timeout
        started = time.monotonic()
        if self._closed:
            late = self._late_thread
            if late is not None:
                # It may hold items in a request; at exit it would be stopped mid-way.
                late.join(limit)
            with self._lock:
                left = bool(self._queue)
            if not left:
                return FlushResult(True, 0, 0, False)
        self._closed = True
        self._stop.set()
        self._wake.set()
        result = self.flush(max(0.0, limit - (time.monotonic() - started)))
        with self._lock:
            entries = list(self._queue)
        if entries:
            lost = len(entries)
            for kind, batch in self._take():
                self._keep_on_disk(kind, batch)
            log.warning("shutdown dropped %d unsent item(s)", lost)
            result = FlushResult(False, 0, result.dropped + lost, result.timed_out)
        return result

    def __enter__(self) -> Client:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.shutdown()

    # --- queueing ---

    def _sends_events(self) -> None:
        """This application sends events itself (`begin`, `resume`, `track_ai`), so a model
        call made outside any turn is not one of its turns: see `tracing._Outgoing.mode`."""
        if self._tracing is not None:
            self._tracing.sends_events()

    def _with_context(self, properties: dict[str, Any] | None) -> dict[str, Any]:
        return {**(properties or {}),
                "$context": {"library": {"name": "unfinished-machines-python",
                                         "version": __version__}}}

    def _next_sent_at(self) -> str:
        """When a patch was made, for the server to order the patches of one event:
        UTC to the microsecond, and never the same twice from one client."""
        with self._lock:
            self._seq = max(self._seq + 1, time.time_ns() // 1000)
            micros = self._seq
        return (datetime.fromtimestamp(micros // 1_000_000, timezone.utc)
                .strftime("%Y-%m-%dT%H:%M:%S") + f".{micros % 1_000_000:06d}Z")

    def _masked(self, value: Any) -> Any:
        """`value` through the application's mask. Raises if the mask does."""
        return value if self._mask is None else self._mask(value)

    def _prepare(self, item: dict[str, Any]) -> dict[str, Any]:
        """Mask, then redact. A field the mask fails on is left out."""
        if self._mask is not None:
            item = _mask_item(item, self._mask)
        if self._redact:
            item = _redact_item(item)
        return item

    def _text(self, value: Any) -> str | None:
        """An input or output as text. It is not cut here: it is cut when it is queued
        (`_stage`), after the mask, where the event is marked as cut and, with uploads on,
        the whole of it is uploaded."""
        if value is None:
            return None
        return text(value, _NO_LIMIT)

    def _stage(self, item: dict[str, Any]) -> tuple[dict[str, Any], list[objects.Pending],
                                                    list[dict[str, str]], bytes]:
        """Find what the item needs uploaded, and make it fit. An input or output that is
        too long, on its own or for the event to be one the server takes whole, is cut, and
        the whole of it is uploaded. Returns the item, the objects it waits for, what will
        not be uploaded, and the item as JSON."""
        staged = objects.stage(item, self._threshold, self._uploads, not self._redact)
        item = staged.item
        data: bytes | None = None
        # An input or output over MAX_TEXT characters is cut, with uploads on or off. The
        # cut text ends in `…[truncated]` and the event says `um.truncated`, as an event
        # does that the server cut; a reader can tell it is not the whole answer.
        full: dict[str, str] = {}
        ai = item.get("ai_data")
        if isinstance(ai, dict):
            for role in ("input", "output"):
                value = ai.get(role)
                if isinstance(value, str) and len(value) > MAX_TEXT:
                    if not full:
                        ai = dict(ai)
                        properties = item.get("properties")
                        item = {**item, "ai_data": ai, "properties": {
                            **(properties if isinstance(properties, dict) else {}),
                            objects.CUT_FLAG: True}}
                    full[role] = value
                    ai[role] = text(value, MAX_TEXT)
        if self._uploads:
            data = encode(item)
            reserve = staged.reserve
            if len(data) + reserve > objects.MAX_EVENT_BYTES:
                item = dict(item)
                cut = objects.fit(item, staged.inline, len(data) + reserve,
                                  lambda it: len(encode(it)) + reserve)
                for role, whole in cut.items():
                    full.setdefault(role, whole)
                data = None
            if full:
                item = dict(item)
                for role in ("input", "output"):
                    if role in full:
                        staged.attach(item, role, full[role])
                data = None
        for lost in staged.failed:
            self._note(lost["reason"])
        return item, staged.pending, staged.failed, encode(item) if data is None else data

    def _note(self, cause: str) -> None:
        """Log why something is not being uploaded: once per cause, then again after ten minutes."""
        now = time.monotonic()
        if now - self._noted.get(cause, -1e9) < 600.0:
            return
        self._noted[cause] = now
        log.error("%s; the event is sent and lists it under %s. Text stays in the event; "
                  "bytes and files are left out", {
            "failed": "an attachment could not be uploaded",
            "too_large": f"an attachment is over {objects.MAX_OBJECT_BYTES} bytes",
            "too_many": f"an event has more than {objects.MAX_EVENT_OBJECTS} uploaded attachments, "
                        f"or more than {objects.MAX_EVENT_OBJECT_BYTES} bytes of them",
            "redaction_on": "redaction is on, and uploaded bytes cannot be redacted",
            "unsupported": "the server does not take uploads",
            "queue": "the queue is full, so the bytes of an attachment were dropped",
            "uploads_off": "uploads are off, so an attachment given as bytes or as a file "
                           "was not sent",
        }.get(cause, "an attachment was not uploaded"), objects.FAILED_FLAG)

    def _enqueue(self, kind: str, item: dict[str, Any], urgent: bool = False) -> None:
        try:
            item = self._prepare(item)
            pending: list[objects.Pending] = []
            failed: list[dict[str, str]] = []
            if kind in ("events", "partial"):
                item, pending, failed, data = self._stage(item)
                if failed and not pending:
                    item = objects.finish(item, [], failed)      # nothing to wait for
                    data = encode(item)
            else:
                data = encode(item)
            entry = _Entry(kind, item if kind == "partial" or pending else None, data)
            if pending:
                entry.uploads, entry.failed = pending, failed
                entry.size += sum(upload.held for upload in pending)
        except Exception:  # noqa: BLE001
            # Never send what could not be masked, redacted or written as JSON.
            with self._lock:
                self._dropped += 1
            log.error("masking, redaction failed or the item is not JSON; dropped one %s item",
                      kind)
            return
        self._add(entry, urgent)

    def _enqueue_span(self, resource_spans: dict[str, Any]) -> None:
        """Queue one span, already masked and redacted, as an OTLP/JSON resourceSpans entry."""
        try:
            data = encode(resource_spans)
        except Exception:  # noqa: BLE001
            self._count_lost(1)
            log.error("a span is not JSON; dropped")
            return
        self._add(_Entry("spans", None, data), False)

    def _add(self, entry: _Entry, urgent: bool) -> None:
        with self._lock:
            self._queue.append(entry)
            self._queued_bytes += entry.size
            lost = self._trim()
        self._keep_lost(lost)
        if self._closed:
            # After shutdown the caller must not wait on the network: a short-lived thread
            # sends it, and the exit hook sends what that thread could not.
            self._late()
            return
        self._start_thread()
        if urgent or self._immediate:
            self._wake.set()

    def _count_lost(self, count: int) -> None:
        with self._lock:
            self._dropped += count

    def _trim(self) -> list[_Entry]:
        """Keep the queue inside its limits: first by dropping the bytes of attachments
        that wait to be uploaded, then by dropping the oldest items. An attachment's text is
        not dropped: it is part of its event, as it was before there were uploads.
        Holds `_lock`. Returns the items dropped."""
        if self._queued_bytes > self._max_bytes:
            freed = False
            for entry in self._queue:
                for upload in entry.uploads or ():
                    if upload.held and not upload.settled and not upload.inline:
                        upload.reason, upload.data, upload.text = "failed", None, None
                        entry.size -= upload.held
                        self._queued_bytes -= upload.held
                        upload.held, freed = 0, True
                        if self._queued_bytes <= self._max_bytes:
                            break
                if self._queued_bytes <= self._max_bytes:
                    break
            if freed:
                self._note("queue")
        lost: list[_Entry] = []
        while self._queue and (len(self._queue) > self._max_queue
                               or self._queued_bytes > self._max_bytes):
            entry = self._queue.popleft()
            self._queued_bytes -= entry.size
            lost.append(entry)
        if lost:
            self._dropped += len(lost)
            now = time.monotonic()
            if now - self._drop_logged > 10.0:
                self._drop_logged = now
                log.error("queue full (%d items, %d bytes): dropping the oldest",
                          self._max_queue, self._max_bytes)
        return lost

    def _keep_lost(self, lost: list[_Entry]) -> None:
        """Entries dropped from a full queue, to UM_FAILED_DIR if it is set. Not under `_lock`."""
        if lost and self._spill is not None:
            for entry in lost:
                self._keep_on_disk(entry.kind, [entry])

    def _start_thread(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            with self._lock:
                if self._thread is None or not self._thread.is_alive():
                    self._thread = threading.Thread(target=self._run, name="um-sender",
                                                    daemon=True)
                    self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(self._interval)
            self._wake.clear()
            if self._stop.is_set():
                break                   # shutdown sends what is left, with its own time limit
            try:
                if self._drain(time.monotonic() + SEND_BUDGET, background=True):
                    self._fails = 0
                else:
                    # Not everything got through: wait longer each time, up to half a minute.
                    self._fails += 1
                    self._stop.wait(backoff(self._interval, min(self._fails, 10), MAX_BACKOFF))
            except Exception:
                log.debug("sender error", exc_info=True)

    def _late(self) -> None:
        """Send items recorded after shutdown from a short-lived thread, one at a time."""
        with self._lock:
            if self._late_thread is not None:
                return
            self._late_thread = threading.Thread(target=self._late_run, name="um-late",
                                                 daemon=True)
            self._late_thread.start()

    def _late_run(self) -> None:
        try:
            while True:
                sent = self._drain(time.monotonic() + LATE_BUDGET)
                with self._lock:
                    if not sent or not self._queue:
                        # What is left waits for the exit hook, or for the next item.
                        self._late_thread = None
                        return
        except Exception:  # noqa: BLE001
            log.debug("sender error", exc_info=True)
            with self._lock:
                self._late_thread = None

    def _after_fork(self) -> None:
        # The sender thread does not exist in a forked child, and what the parent queued is
        # the parent's to send: start clean.
        self._lock, self._send_lock = threading.Lock(), threading.Lock()
        self._wake, self._stop = threading.Event(), threading.Event()
        self._thread, self._late_thread, self._queue = None, None, deque()
        self._queued_bytes = self._inflight = self._dropped = self._refusals = 0
        self._fails, self._pause_until = 0, 0.0
        self._session = requests.Session()
        if self._tracing is not None:
            self._tracing.after_fork()
        if self._spill is not None:
            self._spill.after_fork()

    def _atexit(self) -> None:
        # Also sends what was recorded after an earlier shutdown, within `flush_timeout`.
        try:
            self.shutdown()
        except Exception:  # noqa: BLE001
            pass

    # --- sending ---

    def _headers(self) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self._key}",
                   "User-Agent": f"unfinished-machines-python/{__version__}"}
        if self._project:
            headers["X-UM-Project-Id"] = self._project
        return headers

    def _take(self) -> list[tuple[str, list[_Entry]]]:
        """Empty the queue into requests, in order: batches of events, indicators and
        identifies (capped by count and by bytes), batches of spans, and one merged patch per
        event. Items kept after a 500 travel with the batch they failed in, or alone."""
        with self._lock:
            entries = list(self._queue)
            self._queue.clear()
            self._queued_bytes = 0
        out: list[tuple[str, list[_Entry]]] = []
        patches: dict[str, list[_Entry]] = {}
        merged: dict[str, int] = {}
        batch: list[_Entry] = []
        size = 0
        for entry in entries:
            if entry.kind == "partial":
                batch, size = [], 0
                eid = entry.item["event_id"]          # type: ignore[index]
                # Patches are merged only while the result is one the server takes whole:
                # sent apart, each is, and the server puts them together.
                most = len(entry.data) + sum(140 + (upload.held if upload.inline else 0)
                                             for upload in entry.uploads or ())
                most = min(most, objects.MAX_EVENT_BYTES)
                if eid in patches and (not self._uploads
                                       or merged[eid] + most <= objects.MAX_EVENT_BYTES):
                    patches[eid].append(entry)
                    merged[eid] += most
                else:
                    patches[eid] = [entry]
                    merged[eid] = most
                    out.append(("partial", patches[eid]))
                continue
            most = SPAN_BATCH if entry.kind == "spans" else self._upload_size
            fits = (batch and batch[0].kind == entry.kind and len(batch) < most
                    and size + entry.size + 1 <= MAX_BATCH_BYTES
                    and entry.group is batch[0].group)
            if not fits:
                batch, size = [], 2
                out.append((entry.kind, batch))
            batch.append(entry)
            size += entry.size + 1
        return out

    @staticmethod
    def _body(kind: str, entries: list[_Entry]) -> bytes:
        if kind == "spans":
            return b'{"resourceSpans":[' + b",".join(e.data for e in entries) + b"]}"
        if kind != "partial":
            return b"[" + b",".join(e.data for e in entries) + b"]"
        if len(entries) == 1:
            return entries[0].data
        merged = dict(entries[0].item or {})
        for entry in entries[1:]:
            merged = merge_patch(merged, entry.item or {})
        return encode(merged)

    def _drain(self, deadline: float, background: bool = False) -> bool:
        """Send what is queued, giving up at `deadline`. False if something is still unsent."""
        if not self._send_lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            return False                # another sender has the queue; it is not ours to wait for
        try:
            pending = self._take()
            self._inflight = len(pending)
            held: list[_Entry] = []
            # Where this may be the last chance to send (the client is closing, or the process
            # may be frozen once a request ends), uploads get the first half of the time, and
            # no more than half of `flush_timeout`. What is not uploaded by then is given up
            # on, and the events go without it.
            last = self._closed or self._immediate
            now = time.monotonic()
            uploads_by = (now + max(0.0, min(deadline - now, self._flush_timeout) / 2) if last
                          else deadline)
            for i, (kind, entries) in enumerate(pending):
                self._down = False
                # An item is sent only once the objects it names are uploaded or given up on.
                if (any(e.uploads for e in entries)
                        and not self._settle(entries, uploads_by, background, last)):
                    for _kind, rest in pending[i:]:       # out of time: these wait, in order
                        held += rest
                    break
                held += self._deliver(kind, entries, deadline, background)
                self._inflight = len(pending) - i - 1
                if self._down:
                    for _kind, rest in pending[i + 1:]:
                        held += rest
                    break
            self._put_back(held)
            return not held
        finally:
            self._inflight = 0
            self._send_lock.release()

    def _deliver(self, kind: str, entries: list[_Entry], deadline: float,
                 background: bool) -> list[_Entry]:
        """Send one request. Returns the entries to keep for a later try."""
        outcome = self._post(kind, self._body(kind, entries), deadline, background)
        if outcome == "ok":
            return []
        if outcome == "later":
            self._down = True
            return self._aged(kind, entries)
        if outcome == "refused":
            self._lose(kind, entries, "the server refused it")
            return []
        alone = kind == "partial" or len(entries) == 1
        if outcome == "error":
            # A 500 may be the server's trouble, or one item that fails every time. The batch
            # is tried again for a few rounds, then split to find the item, and an item that
            # fails alone is kept until it is too old. None of this holds up the rest.
            for entry in entries:
                entry.tries += 1
            if alone or entries[0].tries < ROUNDS:
                # A whole batch failing may be the server: what is behind it waits for the next
                # round. An item that fails alone holds up nothing.
                self._down = not alone
                group = object()
                for entry in entries:
                    entry.group = group
                return self._aged(kind, entries)
        if not alone:
            # The server answered this body with an error. One item may be the cause:
            # send the halves separately so that the others get through.
            mid = len(entries) // 2
            left = self._deliver(kind, entries[:mid], deadline, background)
            if self._down:
                return left + entries[mid:]
            return left + self._deliver(kind, entries[mid:], deadline, background)
        self._lose(kind, entries, {"large": "it is too large for the server",
                                   "bad": "the server could not read it"}[outcome])
        return []

    # --- uploads ---

    def _settle(self, entries: list[_Entry], deadline: float, background: bool,
                last: bool = False) -> bool:
        """Upload what these entries wait for. False if the time ran out first; with `last`,
        what is not uploaded in time is given up on instead, so the answer is always True."""
        for entry in entries:
            if not entry.uploads:
                continue
            for upload in entry.uploads:
                if not upload.settled:
                    if entry.uploading is None:
                        entry.uploading = time.monotonic()
                    try:
                        done = self._upload(upload, deadline, background,
                                            entry.uploading + objects.EVENT_SECONDS)
                    except Exception:  # noqa: BLE001 - an upload must never cost the event
                        log.debug("an upload failed unexpectedly", exc_info=True)
                        self._give_up(upload, "failed")
                        done = True
                    if not done:
                        if not last:
                            return False
                        if upload.tries:            # tried, and not through in the time there is
                            self._failed(upload)
                        else:
                            self._give_up(upload, "failed")
                if upload.held:                     # its bytes are no longer kept
                    entry.size -= upload.held
                    upload.held = 0
                upload.data = None
            back = [upload.slot for upload in entry.uploads
                    if upload.ref is None and upload.inline and upload.text is not None]
            item = objects.finish(entry.item or {}, entry.uploads, entry.failed)
            entry.data = encode(item)
            if len(entry.data) > objects.MAX_EVENT_BYTES:
                # Text that went back into the event must not cost the event: it is cut to fit.
                objects.fit(item, back, len(entry.data), lambda it: len(encode(it)))
                entry.data = encode(item)
            entry.size = len(entry.data)
            entry.uploads, entry.failed = None, []
            if entry.kind != "partial":
                entry.item = None
        return True

    def _give_up(self, upload: objects.Pending, reason: str, pause: float = 0.0) -> None:
        upload.reason = reason
        if pause > 0:
            self._uploads_paused = time.monotonic() + pause
            self._paused_reason = reason
        self._note(reason)

    def _failed(self, upload: objects.Pending) -> None:
        """Give up on an object that could not be uploaded in the time it had, and try no
        upload for a while: a minute, then twice as long each time the first one after the
        pause fails too, up to ten minutes. One upload that works makes it a minute again.

        Events wait for their uploads, so without this a store that cannot be reached would
        hold every event for as long as an upload may take, and a busy queue would overflow."""
        pause = min(objects.FAILURE_PAUSE * 2 ** self._upload_failures, objects.MAX_FAILURE_PAUSE)
        self._upload_failures = min(self._upload_failures + 1, 16)
        self._give_up(upload, "failed", pause)

    def _upload(self, upload: objects.Pending, deadline: float, background: bool,
                budget: float) -> bool:
        """Upload one object, or give up on it. False if neither happened before `deadline`.
        `budget` is when the time of the object's event for all its uploads is spent."""
        if time.monotonic() < self._uploads_paused:
            # No uploads for now: until one is tried again, nothing is read, hashed or asked.
            self._give_up(upload, self._paused_reason)
            return True
        if upload.started is None and time.monotonic() >= budget:
            # The uploads before it took all the time its event has. The events behind it must
            # not each wait that long too.
            self._failed(upload)
            return True
        if upload.data is None:                     # made here, never in the caller's thread
            if upload.text is not None:
                objects.to_bytes(upload)
            else:
                try:
                    with open(upload.path or "", "rb") as handle:
                        upload.data = handle.read(objects.MAX_OBJECT_BYTES + 1)
                except OSError:
                    self._give_up(upload, "failed")
                    return True
            if not upload.data or len(upload.data) > objects.MAX_OBJECT_BYTES:
                self._give_up(upload, "too_large" if upload.data else "failed")
                return True
        if upload.sha is None:
            upload.sha = hashlib.sha256(upload.data).hexdigest()
        if upload.sha in self._uploaded:
            self._uploaded.move_to_end(upload.sha)
            upload.ref = objects.REF + upload.sha
            return True
        if upload.started is None:
            upload.started = time.monotonic()
        end = min(upload.started + objects.SECONDS, budget)
        while True:
            now = time.monotonic()
            wait = max(0.0, self._pause_until - now)
            if upload.tries:
                wait = max(wait, objects.WAITS[min(upload.tries, len(objects.WAITS)) - 1]
                           * random.uniform(0.5, 1.0))
            if upload.tries >= objects.ATTEMPTS or now + wait >= end:
                self._failed(upload)
                return True
            if wait:
                if now + wait > deadline:
                    return False
                if self._stop.wait(wait) and background:
                    return False
            left = min(deadline, end) - time.monotonic()
            if left <= 0:
                if time.monotonic() >= deadline:
                    return False
                continue
            upload.tries += 1
            outcome = self._upload_once(upload, left)
            if outcome in ("ok", "have"):
                if outcome == "ok":
                    # Only bytes that the store took show that it can be reached. That the
                    # project has an object already shows that the server answers, no more.
                    self._upload_failures = 0
                self._uploaded[upload.sha] = None
                while len(self._uploaded) > objects.REMEMBERED:
                    self._uploaded.popitem(last=False)
                upload.ref = objects.REF + upload.sha
                return True
            if outcome in ("redaction_on", "unsupported"):      # the server takes no uploads
                self._give_up(upload, outcome, objects.REFUSED_PAUSE)
                return True
            if outcome == "too_large":
                self._give_up(upload, outcome)
                return True
            if outcome == "failed":                 # asking again would get the same answer
                self._failed(upload)
                return True

    def _upload_once(self, upload: objects.Pending, left: float) -> str:
        """One attempt: ask where to send the bytes, then send them. Returns "ok" (the bytes
        were sent and taken), "have" (the project had them already, so none were sent),
        "again", or why the object will not be taken: "redaction_on", "unsupported" (the
        server has no uploads), "too_large" or "failed"."""
        end = time.monotonic() + left
        data = upload.data or b""
        token = otel_context.attach(
            otel_context.set_value(otel_context._SUPPRESS_INSTRUMENTATION_KEY, True))
        try:
            try:
                response = self._session.post(
                    f"{self._endpoint}/objects",
                    data=encode({"sha256": upload.sha, "size": len(data),
                                 "content_type": upload.content_type}),
                    headers={**self._headers(), "Content-Type": "application/json"},
                    timeout=(min(5.0, left), min(15.0, left)), allow_redirects=False)
            except requests.RequestException as exc:
                log.debug("asking for an upload failed: %s", type(exc).__name__)
                return "again"
            status = response.status_code
            if status == 403:
                return "redaction_on" if _error_code(response) == "redaction_on" else "failed"
            if status == 413:
                return "too_large"
            if status in (404, 405, 501):           # a server from before uploads
                return "unsupported"
            if status in LATER_STATUS or status >= 500:
                retry_after = response.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    self._pause_until = time.monotonic() + min(float(retry_after), MAX_RETRY_AFTER)
                return "again"
            if not 200 <= status < 300:
                log.debug("the server answered a request for an upload with status %d", status)
                return "failed"
            try:
                slot = response.json()
            except ValueError:
                slot = None
            if isinstance(slot, dict) and slot.get("uploaded") is True:
                return "have"
            where = slot.get("upload") if isinstance(slot, dict) else None
            if not isinstance(where, dict) or not isinstance(where.get("url"), str):
                # It answered, but not as a server with uploads does: it does not know them.
                return "unsupported"
            if not allowed_url(where["url"], self._allow_http):
                # The bytes would cross the network in the clear: the event goes without them.
                if not self._noted_address:
                    self._noted_address = True
                    log.error("the server gave an upload address that is not https on a host "
                              "that is not local; nothing is uploaded there")
                return "failed"
            headers = where.get("headers")
            left = end - time.monotonic()
            if left <= 0:
                return "again"
            try:
                # The address is the permission: it gets no key, nothing from a netrc file,
                # and it is not followed elsewhere.
                sent = self._session.put(
                    where["url"], data=objects.Body(data, end),
                    headers=({str(k): str(v) for k, v in headers.items()}
                             if isinstance(headers, dict) else {}),
                    timeout=(min(5.0, left), min(15.0, left)), allow_redirects=False,
                    auth=_no_auth)
            except (requests.RequestException, objects.OutOfTime) as exc:
                log.debug("an upload failed: %s", type(exc).__name__)
                return "again"
            return "ok" if 200 <= sent.status_code < 300 else "again"
        finally:
            otel_context.detach(token)

    def _aged(self, kind: str, entries: list[_Entry]) -> list[_Entry]:
        """The entries still young enough to keep."""
        now = time.monotonic()
        for entry in entries:
            if entry.first_fail is None:
                entry.first_fail = now
        if now - min(e.first_fail for e in entries) > self._max_age:    # type: ignore[type-var]
            self._lose(kind, entries, f"undelivered for {int(self._max_age)} s")
            return []
        return entries

    def _lose(self, kind: str, entries: list[_Entry], why: str) -> None:
        count = 1 if kind == "partial" else len(entries)
        with self._lock:
            self._dropped += count
        kept = self._keep_on_disk(kind, entries)
        log.error("dropped %d %s item(s): %s%s", count, PATHS[kind], why,
                  "; kept in UM_FAILED_DIR" if kept else "")

    def _keep_on_disk(self, kind: str, entries: list[_Entry]) -> bool:
        """Write the request body these entries make to UM_FAILED_DIR, if it is set. The body
        is what would have been sent: masked, redacted, and without uploads still to do."""
        if self._spill is None or not entries:
            return False
        try:
            for entry in entries:
                if entry.uploads:
                    for upload in entry.uploads:
                        if not upload.settled:
                            upload.reason = "failed"
                    entry.item = objects.finish(entry.item or {}, entry.uploads, entry.failed)
                    entry.data = encode(entry.item)
                    entry.uploads, entry.failed = None, []
            return self._spill.write(PATHS[kind], self._body(kind, entries))
        except Exception:  # noqa: BLE001
            log.debug("could not keep a request body on disk", exc_info=True)
            return False

    def _put_back(self, entries: list[_Entry]) -> None:
        if not entries:
            return
        with self._lock:
            self._queue.extendleft(reversed(entries))
            self._queued_bytes += sum(e.size for e in entries)
            lost = self._trim()
        self._keep_lost(lost)

    def _post(self, kind: str, body: bytes, deadline: float, background: bool) -> str:
        """Returns "ok"; "later" (not delivered, the request is fine); "error" (the
        server answered 5xx every time); "large" (413); "bad" (another 4xx about
        this body); or "refused" (the key or address is wrong)."""
        url = f"{self._endpoint}/{PATHS[kind]}"
        headers = {**self._headers(), "Content-Type": "application/json"}
        if len(body) > GZIP_OVER:
            body = gzip.compress(body, 5)
            headers["Content-Encoding"] = "gzip"
        outcome = "later"
        for attempt in range(ATTEMPTS):
            wait = max(0.0, self._pause_until - time.monotonic())
            if attempt:
                wait = max(wait, RETRY_WAITS[attempt - 1] * random.uniform(0.5, 1.0))
            if wait:
                if time.monotonic() + wait > deadline:
                    return "later"
                if self._stop.wait(wait) and background:
                    return "later"
            left = deadline - time.monotonic()
            if left <= 0:
                return "later"
            # Our own requests must not show up as spans in the application's traces.
            token = otel_context.attach(
                otel_context.set_value(otel_context._SUPPRESS_INSTRUMENTATION_KEY, True))
            try:
                # A redirect is never followed: the key and the body go to this address only.
                response = self._session.post(url, data=body, headers=headers,
                                              timeout=(min(5.0, left), min(15.0, left)),
                                              allow_redirects=False)
            except requests.RequestException as exc:
                log.debug("send to %s failed: %s", PATHS[kind], type(exc).__name__)
                outcome = "later"
                continue
            finally:
                otel_context.detach(token)
            status = response.status_code
            if 200 <= status < 300:
                self._refusals = 0
                self._report(kind, response)
                return "ok"
            if status in LATER_STATUS or status >= 500:
                retry_after = response.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    self._pause_until = time.monotonic() + min(float(retry_after),
                                                                MAX_RETRY_AFTER)
                outcome = "later" if status in LATER_STATUS else "error"
                continue
            if status == 413:
                return "large"
            if status in REFUSED_STATUS or 300 <= status < 400:
                self._refused(kind, response)
                return "refused"
            log.error("the server answered a %s request with status %d", PATHS[kind], status)
            return "bad"
        log.warning("could not deliver to %s after %d attempts", PATHS[kind], ATTEMPTS)
        return outcome

    def _refused(self, kind: str, response: requests.Response) -> None:
        """Log a refusal: each of the first few, then once that nothing will get through."""
        status = response.status_code
        self._refusals += 1
        if 300 <= status < 400:
            try:
                where = urlsplit(response.headers.get("Location", "")).hostname
            except ValueError:
                where = None
            what = (f"redirected a {PATHS[kind]} request with status {status} to "
                    f"{where or 'another path'}; redirects are not followed")
        else:
            what = f"refused a {PATHS[kind]} request with status {status}"
        if self._refusals < LOUD_AFTER:
            log.error("the server %s; it is not retried", what)
        elif self._refusals == LOUD_AFTER:
            log.error("the server %s. That is %d refusals in a row: nothing will be delivered "
                      "until the write key or the endpoint is fixed", what, LOUD_AFTER)
        else:
            log.debug("the server %s", what)

    def _report(self, kind: str, response: requests.Response) -> None:
        try:
            body = response.json()
        except ValueError:
            return
        if not isinstance(body, dict):
            return
        rejected = body.get("rejected") or []
        if rejected:
            with self._lock:
                self._dropped += len(rejected)
            log.error("the server rejected %d %s item(s): %s", len(rejected), kind, rejected[:3])
        partial = body.get("partialSuccess")
        spans = partial.get("rejectedSpans") if isinstance(partial, dict) else None
        if kind == "spans" and spans:
            try:
                count = int(spans)
            except (TypeError, ValueError):
                count = 0
            with self._lock:
                self._dropped += count
            log.error("the server rejected %d span(s): %s", count, partial.get("errorMessage"))
        warnings = body.get("warnings") or []
        if warnings:
            log.warning("the server changed %d %s item(s): %s", len(warnings), kind,
                        warnings[:3])

    def _take_dropped(self) -> int:
        with self._lock:
            dropped, self._dropped = self._dropped, 0
        return dropped

    def _flush(self, timeout: float) -> FlushResult:
        if not self.enabled:
            return FlushResult(True, 0, 0, False)
        if self._tracing is not None:
            self._tracing.release()               # model calls held outside any turn
        deadline = time.monotonic() + timeout
        sent = self._drain(deadline)              # spans are on the same queue
        with self._lock:
            pending = len(self._queue) + self._inflight
        dropped = self._take_dropped()
        timed_out = time.monotonic() >= deadline
        delivered = sent and pending == 0 and dropped == 0
        return FlushResult(delivered, pending, dropped, timed_out)


_NO_LIMIT = 1 << 62


def _no_auth(request: Any) -> Any:
    """For a request that must carry no Authorization header."""
    return request


def _error_code(response: requests.Response) -> str:
    try:
        return str(response.json()["error"]["code"])
    except (ValueError, KeyError, TypeError):
        return ""


_sigterm_clients: weakref.WeakSet[Client] = weakref.WeakSet()
_sigterm_installed = False


def _on_sigterm(client: Client) -> None:
    """Flush on SIGTERM, then do what the process would have done anyway: call the
    handler the application had installed, or die of the signal."""
    global _sigterm_installed
    _sigterm_clients.add(client)
    if _sigterm_installed or threading.current_thread() is not threading.main_thread():
        return
    try:
        previous = signal.getsignal(signal.SIGTERM)
        if previous is signal.SIG_IGN or previous is None:
            return                      # ignored, or set outside Python: leave it alone

        def handler(signum: int, frame: Any) -> None:
            # In a thread, with a limit: the interrupted code may hold one of our locks.
            def work() -> None:
                for c in list(_sigterm_clients):
                    try:
                        # Spans that end while the application winds up are still taken,
                        # and sent at exit.
                        c._shutdown(min(c._flush_timeout, 5.0), spans=True)
                    except Exception:  # noqa: BLE001
                        pass
            worker = threading.Thread(target=work, name="um-sigterm", daemon=True)
            worker.start()
            worker.join(5.5)
            if callable(previous):
                previous(signum, frame)
            else:
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
                os.kill(os.getpid(), signal.SIGTERM)

        signal.signal(signal.SIGTERM, handler)
        _sigterm_installed = True
    except (ValueError, OSError):
        pass


def _mask_item(item: dict[str, Any], mask: Callable[[Any], Any]) -> dict[str, Any]:
    """The item with every piece of content passed through `mask`: input, output,
    tool calls, attachments and property values. A value the mask raises on is left out."""
    gone = object()

    def run(value: Any) -> Any:
        try:
            return mask(value)
        except Exception:  # noqa: BLE001
            log.error("the mask raised an error; the field is left out")
            return gone

    def over(source: dict[str, Any], keys: Any) -> dict[str, Any]:
        out = dict(source)
        for key in keys:
            if out.get(key) is not None:
                value = run(out[key])
                if value is gone:
                    del out[key]
                else:
                    out[key] = value
        return out

    out = dict(item)
    ai = out.get("ai_data")
    if isinstance(ai, dict):
        ai = over(ai, ("input", "output"))
        if isinstance(ai.get("tool_calls"), list):
            ai["tool_calls"] = [over(call, ("input", "output", "error")) if isinstance(call, dict)
                                else call for call in ai["tool_calls"]]
        out["ai_data"] = ai
    if isinstance(out.get("attachments"), list):
        out["attachments"] = [over(a, ("value",)) if isinstance(a, dict) else a
                              for a in out["attachments"]]
    for field in ("properties", "traits"):
        if isinstance(out.get(field), dict):
            out[field] = over(out[field], [k for k in out[field] if k != "$context"])
    return out


def _redact_item(item: dict[str, Any]) -> dict[str, Any]:
    """The item with the text a user or model wrote redacted: input, output,
    tool calls and attachments. IDs, names and properties are left alone."""
    out = dict(item)
    ai = out.get("ai_data")
    if isinstance(ai, dict):
        ai = dict(ai)
        for key in ("input", "output"):
            if isinstance(ai.get(key), str):
                ai[key] = redact(ai[key])
        if isinstance(ai.get("tool_calls"), list):
            ai["tool_calls"] = [
                {k: redact(v) if k in ("input", "output", "error") and isinstance(v, str) else v
                 for k, v in call.items()} for call in ai["tool_calls"]]
        out["ai_data"] = ai
    if isinstance(out.get("attachments"), list):
        out["attachments"] = [
            {**a, "value": redact(a["value"])} if isinstance(a.get("value"), str) else a
            for a in out["attachments"]]
    props = out.get("properties")
    if isinstance(props, dict):
        out["properties"] = {
            k: redact(v) if k in ("comment", "after", "error") and isinstance(v, str) else v
            for k, v in props.items()}
    return out


def _redact_body(body: Any) -> Any:
    if isinstance(body, list):
        return [_redact_item(item) for item in body]
    return _redact_item(body)


def _prune(value: dict[str, Any]) -> dict[str, Any]:
    """Drop None values and empty containers, at any depth."""
    out: dict[str, Any] = {}
    for key, item in value.items():
        if isinstance(item, dict):
            item = _prune(item)
        if item is None or item == {} or item == []:
            continue
        out[key] = item
    return out
