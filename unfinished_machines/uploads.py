"""Bytes that are too large for an event.

An attachment given as bytes or as a file, an attachment's text over the upload
threshold, and the whole of an input or output that had to be cut are uploaded as
objects: the bytes go up once, and the event names them with a reference.

This module decides what an event needs uploaded and writes the outcome back into
it. The client does the sending, from its background thread.
"""

from __future__ import annotations

import base64
import binascii
import json
import mimetypes
import os
import re
import time
from collections.abc import Callable, Iterator
from typing import Any

REF = "um-object://"
MAX_OBJECT_BYTES = 25 * 1024 * 1024         # one object
MAX_EVENT_OBJECTS = 20                      # the objects one event may name
MAX_EVENT_OBJECT_BYTES = 100 * 1024 * 1024  # and their bytes together
UPLOAD_THRESHOLD = 32 * 1024                # attachment text longer than this is uploaded
ATTEMPTS = 3                                # per object, each starting again from the request
WAITS = (0.5, 2.0)                          # seconds before the second and third attempt
SECONDS = 60.0                              # per object, from its first attempt
EVENT_SECONDS = 60.0                        # and per event, for all its objects together
REFUSED_PAUSE = 600.0                       # no uploads for this long once the server takes none
FAILURE_PAUSE = 60.0                        # nor for this long once an object could not be uploaded,
MAX_FAILURE_PAUSE = 600.0                   # twice as long each time the next one fails too, up to this
REMEMBERED = 1000                           # object ids known to be uploaded
FAILED_FLAG = "um.upload_failed"            # the property that lists what was not uploaded
MAX_EVENT_BYTES = 1024 * 1024 - 1024        # the server takes 1 MiB for one event
CUT = "…[truncated]"                        # the end of a text cut to make its event fit,
CUT_FLAG = "um.truncated"                   # and the property set on that event: as the server marks one
KEEP_BYTES = 1024                           # a text is never cut shorter than this to make an event fit
CHUNK = 256 * 1024

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_CONTENT_TYPE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9!#$&^_.+-]{0,62}/[A-Za-z0-9][A-Za-z0-9!#$&^_.+-]{0,62}$")
_DATA_URL = re.compile(r"^data:([^;,]*)((?:;[^;,]*)*?);base64,", re.IGNORECASE)


class Pending:
    """One object an event waits for. `slot` is the attachment that will name it.

    The object is `data`, or the file at `path`, or `text`, which the sender turns into
    bytes. With `inline` the text is an attachment's own value: if it is not uploaded it
    goes back into the event, where it was before there were uploads."""

    __slots__ = ("slot", "name", "data", "path", "content_type", "text", "inline", "held",
                 "sha", "tries", "started", "ref", "reason")

    def __init__(self, slot: dict[str, Any], name: str, data: bytes | None, path: str | None,
                 content_type: str, text: str | None = None, inline: bool = False,
                 held: int = 0):
        self.slot, self.name, self.data, self.path = slot, name, data, path
        self.content_type, self.text, self.inline = content_type, text, inline
        self.held = held                                    # bytes kept in memory for it
        self.sha: str | None = None
        self.tries = 0
        self.started: float | None = None
        self.ref: str | None = None
        self.reason: str | None = None

    @property
    def settled(self) -> bool:
        return self.ref is not None or self.reason is not None


class OutOfTime(Exception):
    """The upload's time ran out while its bytes were being sent."""


class Body:
    """Bytes sent a piece at a time, so that a slow connection cannot hold a send past `until`."""

    def __init__(self, data: bytes, until: float):
        self._data, self._until = data, until

    def __len__(self) -> int:
        return len(self._data)

    def __iter__(self) -> Iterator[memoryview]:
        view = memoryview(self._data)
        for start in range(0, len(view), CHUNK):
            if time.monotonic() > self._until:
                raise OutOfTime()
            yield view[start:start + CHUNK]


def is_ref(value: Any) -> bool:
    return isinstance(value, str) and value.startswith(REF) and bool(_SHA256.match(value[len(REF):]))


def _media_type(given: Any, name: str, default: str) -> str:
    """A media type the server takes: the one given, or the one the name suggests."""
    for candidate in (given, mimetypes.guess_type(name)[0] if name else None, default):
        if isinstance(candidate, str):
            candidate = candidate.split(";")[0].strip()
            if _CONTENT_TYPE.match(candidate):
                return candidate
    return "application/octet-stream"


def _over(value: str, threshold: int) -> bool:
    """True if `value` is more than `threshold` bytes of UTF-8."""
    if len(value) > threshold:
        return True
    return len(value) * 4 > threshold and len(value.encode("utf-8", "replace")) > threshold


def _inline(value: str) -> tuple[bytes, str | None]:
    """The bytes to upload for an attachment's text, and their type if the text says it:
    a base64 `data:` address is uploaded as what it holds."""
    found = _DATA_URL.match(value[:200])
    if found:
        try:
            return base64.b64decode(value[found.end():], validate=True), found.group(1) or None
        except (binascii.Error, ValueError):
            pass
    return value.encode("utf-8", "replace"), None


def to_bytes(upload: Pending) -> None:
    """Turn an object that is text into the bytes to upload. An attachment's base64 `data:`
    address is uploaded as what it holds, with the type it names."""
    if not upload.inline:
        upload.data = (upload.text or "").encode("utf-8", "replace")
        return
    upload.data, declared = _inline(upload.text or "")
    upload.content_type = _media_type(
        upload.content_type or declared, "",
        "text/plain" if declared is None else "application/octet-stream")


class Staged:
    """What staging an item gave: the `item` to queue; the objects it waits for (`pending`);
    what will not be uploaded (`failed`, each {"name", "reason"}); the attachments whose text
    is in the event though it was to be uploaded (`inline`); and `attach(item, role, whole)`,
    which has the whole text of a cut input or output uploaded as one more attachment of
    `item`."""

    __slots__ = ("item", "pending", "failed", "inline", "attach")

    def __init__(self, item: dict[str, Any], pending: list[Pending],
                 failed: list[dict[str, str]], inline: list[dict[str, Any]], attach: Any):
        self.item, self.pending, self.failed = item, pending, failed
        self.inline, self.attach = inline, attach

    @property
    def reserve(self) -> int:
        """Bytes the item may grow by once its uploads are settled: a reference or a line
        under `um.upload_failed` for each object, and room for the whole of an input and an
        output to be attached."""
        return (512 + sum(140 + json_bytes(upload.name) for upload in self.pending)
                + sum(60 + json_bytes(lost["name"]) for lost in self.failed))


def stage(item: dict[str, Any], threshold: int, enabled: bool, binary: bool) -> Staged:
    """What the attachments of `item` need uploaded.

    `enabled` is false when uploads are off; `binary` is false when the client redacts, since
    bytes cannot be redacted. The caller's attachments are not changed.
    """
    attachments = item.get("attachments")
    if not isinstance(attachments, list):
        attachments = []
    kept: list[Any] = []
    pending: list[Pending] = []
    failed: list[dict[str, str]] = []
    inline: list[dict[str, Any]] = []
    count = total = 0

    def admit(slot: dict[str, Any], name: str, content_type: str, *, data: Any = None,
              path: str | None = None, text: str | None = None, size: int = 0,
              inline: bool = False) -> bool:
        """Have one object uploaded: bytes, a file, or text of `size` bytes. False, with the
        reason listed, if it cannot be."""
        nonlocal count, total
        reason = None
        if not enabled:
            reason = "uploads_off"
        elif text is None and not binary:
            reason = "redaction_on"
        elif text is None:
            try:
                size = (memoryview(data).nbytes if data is not None
                        else os.path.getsize(path))                           # type: ignore[arg-type]
            except OSError:
                reason = "failed"
        if reason is None:
            if size < 1:
                reason = "failed"
            elif size > MAX_OBJECT_BYTES:
                reason = "too_large"
            elif count >= MAX_EVENT_OBJECTS or total + size > MAX_EVENT_OBJECT_BYTES:
                reason = "too_many"
        if reason is not None:
            failed.append({"name": name, "reason": reason})
            return False
        count += 1
        total += size
        if data is not None and not isinstance(data, bytes):
            data = bytes(data)       # a copy: it is sent later, and the caller may reuse its buffer
        # A file is read only when it is sent, so none of it is held until then.
        pending.append(Pending(slot, name, data, path, content_type, text, inline,
                               0 if path is not None else size))
        return True

    for attachment in attachments:
        if not isinstance(attachment, dict):
            kept.append(attachment)
            continue
        slot = dict(attachment)
        path = slot.pop("path", None)
        given = slot.pop("content_type", None)
        value = slot.get("value")
        if isinstance(value, os.PathLike):
            path = value
        label = slot.get("name") if isinstance(slot.get("name"), str) else ""
        fallback = label or str(slot.get("type") or "attachment")
        if path is not None:
            try:
                path = os.fsdecode(path)
            except TypeError:
                failed.append({"name": fallback, "reason": "failed"})
                continue
            slot.pop("value", None)
            if not label:
                label = slot["name"] = os.path.basename(path) or "file"
            if admit(slot, label, _media_type(given, label, "application/octet-stream"), path=path):
                kept.append(slot)
        elif isinstance(value, (bytes, bytearray, memoryview)):
            del slot["value"]
            if admit(slot, fallback, _media_type(given, label, "application/octet-stream"),
                     data=value):
                kept.append(slot)
        elif enabled and isinstance(value, str) and not is_ref(value) and _over(value, threshold):
            # The bytes are the text itself, whatever the name ends in, unless it is a base64
            # data: address. Which it is, is settled when the text is turned into bytes.
            utf8 = len(value.encode("utf-8", "replace"))
            found = _DATA_URL.match(value[:200])
            if admit(slot, fallback, given if isinstance(given, str) else "", text=value,
                     size=(len(value) - found.end()) * 3 // 4 if found else utf8, inline=True):
                del slot["value"]
                pending[-1].held = utf8
            else:
                inline.append(slot)  # not uploaded: it stays in the event, as it always did
            kept.append(slot)
        else:
            if is_ref(value):
                count += 1           # uploaded by the application; it counts towards the limit
            kept.append(slot)

    def attach(item: dict[str, Any], role: str, whole: str) -> None:
        name = f"{role}.txt"
        slot = {"type": "text", "role": role, "name": name}
        if admit(slot, name, "text/plain", text=whole,
                 size=len(whole.encode("utf-8", "replace"))):
            kept.append(slot)
            item["attachments"] = kept

    if attachments:
        item = dict(item)
        if kept:
            item["attachments"] = kept
        else:
            item.pop("attachments", None)
    return Staged(item, pending, failed, inline, attach)


def finish(item: dict[str, Any], pending: list[Pending],
           failed: list[dict[str, str]]) -> dict[str, Any]:
    """`item` once its uploads are settled: each attachment names its object. What was not
    uploaded is listed under `um.upload_failed`. An attachment's text then stays in the
    event, where it was before there were uploads; bytes, a file, and the whole of a cut
    input or output have no place there and are left out."""
    failed = list(failed)
    gone = []
    for upload in pending:
        if upload.ref is not None:
            upload.slot["value"] = upload.ref
            continue
        failed.append({"name": upload.name, "reason": upload.reason or "failed"})
        if upload.inline and upload.text is not None:
            upload.slot["value"] = upload.text
        else:
            gone.append(upload.slot)
    if gone:
        kept = [a for a in item.get("attachments") or [] if not any(a is slot for slot in gone)]
        if kept:
            item["attachments"] = kept
        else:
            item.pop("attachments", None)
    if failed:
        properties = item.get("properties")
        properties = dict(properties) if isinstance(properties, dict) else {}
        before = properties.get(FAILED_FLAG)
        properties[FAILED_FLAG] = [*before, *failed] if isinstance(before, list) else failed
        item["properties"] = properties
    return item


def json_bytes(value: str) -> int:
    """How many bytes `value` is as a JSON string in UTF-8, quotes included."""
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8", "replace"))


def cut(value: str, size: int) -> str:
    """`value` cut to at most `size` bytes as a JSON string, the mark of the cut included.
    Never inside a character."""
    room = size - 2 - len(CUT.encode("utf-8"))
    keep = len(value)
    have = json_bytes(value) - 2
    while keep > 0 and have > room:
        keep = max(0, min(keep - 1, keep * room // have))
        have = json_bytes(value[:keep]) - 2
    return value[:keep] + CUT


def shrink(leaves: list[tuple[dict[str, Any], str]],
           excess: int) -> list[tuple[dict[str, Any], str]]:
    """Cut the longest of these texts, in place, so that `excess` bytes of JSON go: the
    longest first, down to a common size and never below KEEP_BYTES, as the server does.
    Returns the ones that were cut."""
    sized = []
    for node, key in leaves:
        value = node.get(key)
        if isinstance(value, str) and len(value) * 6 > KEEP_BYTES:
            size = json_bytes(value)
            if size > KEEP_BYTES:
                sized.append((node, key, size))
    if not sized:
        return []
    excess += 64
    low, high = KEEP_BYTES, max(size for _node, _key, size in sized)
    while low < high:                       # the largest common size that removes enough
        mid = (low + high + 1) // 2
        if sum(max(0, size - mid) for _node, _key, size in sized) >= excess:
            low = mid
        else:
            high = mid - 1
    done = []
    for node, key, size in sized:
        if size > low:
            node[key] = cut(node[key], low)
            done.append((node, key))
    return done


def fit(item: dict[str, Any], slots: list[dict[str, Any]], size: int,
        measure: Callable[[dict[str, Any]], int]) -> dict[str, str]:
    """Make `item` fit what the server takes for one event. `size` is its size as JSON now,
    and `measure(item)` gives it again.

    Cut first is the text of the attachments in `slots`: text that was to be uploaded and is
    in the event instead. Then the input and the output, the longest first. `item` is changed
    in place, and says under `um.truncated` that text was cut from it. Returns the whole of
    each input or output that was cut, by role."""
    whole: dict[str, str] = {}
    changed = False
    if size > MAX_EVENT_BYTES and shrink([(slot, "value") for slot in slots],
                                         size - MAX_EVENT_BYTES):
        changed = True
        size = measure(item)
    ai = item.get("ai_data")
    if size > MAX_EVENT_BYTES and isinstance(ai, dict):
        ai = dict(ai)
        before = {role: ai[role] for role in ("input", "output") if isinstance(ai.get(role), str)}
        done = shrink([(ai, role) for role in before], size - MAX_EVENT_BYTES)
        if done:
            changed = True
            item["ai_data"] = ai
            whole = {role: before[role] for _node, role in done}
    if changed:
        properties = item.get("properties")
        item["properties"] = {**(properties if isinstance(properties, dict) else {}),
                              CUT_FLAG: True}
    return whole
