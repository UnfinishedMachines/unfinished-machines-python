"""Read your data back: a small client for the Query API.

    from unfinished_machines import Reader

    reader = Reader()                       # reads UM_READ_KEY
    for event in reader.events(indicator="tool_error", limit=20):
        print(event["event_id"], event["ai_data"].get("input"))

Unlike the sending client, a Reader raises: a script that reads wants to know
when a read failed. Errors are `ReadError`, with the HTTP status and code.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from typing import Any
from urllib.parse import quote, urlsplit

import requests

from .addresses import allowed_url, refused_message

DEFAULT_ENDPOINT = "https://api.unfinishedmachines.com/v1"


class ReadError(Exception):
    """The server refused a read, or could not be reached."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(f"{status} {code}: {message}" if status else message)
        self.status, self.code, self.message = status, code, message


class Reader:
    def __init__(self, read_key: str | None = None, *, endpoint: str | None = None,
                 timeout: float = 30.0, allow_http: bool | None = None):
        self._key = read_key or os.environ.get("UM_READ_KEY", "")
        if not self._key:
            raise ValueError("no read key: pass read_key or set UM_READ_KEY")
        self._endpoint = (endpoint or os.environ.get("UM_ENDPOINT") or DEFAULT_ENDPOINT).rstrip("/")
        if not allowed_url(self._endpoint, allow_http):
            raise ValueError(refused_message(self._endpoint))
        self._timeout = timeout
        self._session = requests.Session()
        self._session.headers["Authorization"] = f"Bearer {self._key}"

    def _get(self, path: str, params: dict[str, Any] | None = None, raw: bool = False) -> Any:
        params = {k: v for k, v in (params or {}).items() if v is not None}
        for attempt in range(3):
            try:
                # Never to another address: the key goes to the endpoint only.
                response = self._session.get(f"{self._endpoint}/{path}", params=params,
                                             timeout=self._timeout, allow_redirects=False)
            except requests.RequestException as exc:
                raise ReadError(0, "unreachable",
                                f"could not reach the server ({type(exc).__name__})") from None
            if response.status_code != 429 or attempt == 2:
                break
            # Over the project's requests per second: wait as told, at most twice.
            try:
                wait = float(response.headers.get("Retry-After", 1))
            except ValueError:
                wait = 1.0
            time.sleep(min(max(wait, 0.1), 5.0))
        if 300 <= response.status_code < 400:
            where = urlsplit(response.headers.get("Location", "")).hostname or "another path"
            raise ReadError(response.status_code, "redirect",
                            f"the server redirected the request to {where}; redirects are not "
                            f"followed. Check UM_ENDPOINT")
        if response.status_code != 200:
            try:
                error = response.json()["error"]
                code, message = error["code"], error["message"]
            except Exception:  # noqa: BLE001
                code, message = "error", response.text[:200]
            raise ReadError(response.status_code, code, message)
        return response.text if raw else response.json()

    # --- events ---

    def events(self, *, limit: int | None = None, page_size: int = 100,
               **filters: Any) -> Iterator[dict[str, Any]]:
        """Events that match the filters, newest first, fetched a page at a time.

        Filters: user_id, convo_id, event, model, status, q, indicator, failed_tool,
        start, end. `limit` stops after that many events; None means all of them.
        """
        cursor, seen = None, 0
        while limit is None or seen < limit:
            size = page_size if limit is None else min(page_size, limit - seen)
            page = self._get("events", {**filters, "limit": size, "cursor": cursor})
            yield from page["events"]
            seen += len(page["events"])
            cursor = page.get("next_cursor")
            if not cursor:
                return

    def event(self, event_id: str, *, wait: float | None = None) -> dict[str, Any] | None:
        """One event with its indicators and spans, or None if there is no such event.
        `wait` holds the request for up to that many seconds until it exists."""
        try:
            return self._get(f"events/{quote(event_id, safe='')}", {"wait": wait})
        except ReadError as exc:
            if exc.status == 404:
                return None
            raise

    def check(self, event_id: str, *, wait: float | None = None) -> dict[str, Any]:
        """The integration check for one event."""
        return self._get(f"events/{quote(event_id, safe='')}/check", {"wait": wait})

    def count(self, **filters: Any) -> int:
        return self._get("events/count", filters)["count"]

    def timeseries(self, interval: str = "day", **filters: Any) -> list[dict[str, Any]]:
        return self._get("events/timeseries", {**filters, "interval": interval})["points"]

    def export(self, format: str = "jsonl", *, limit: int | None = None,  # noqa: A002
               **filters: Any) -> str:
        """Matching events as JSON Lines or CSV text, up to 10,000."""
        return self._get("events/export", {**filters, "format": format, "limit": limit}, raw=True)

    # --- everything else ---

    def spans(self, *, event_id: str | None = None, trace_id: str | None = None) -> list[dict]:
        return self._get("traces", {"event_id": event_id, "trace_id": trace_id})["spans"]

    def indicators(self) -> list[dict[str, Any]]:
        return self._get("indicators")["indicators"]

    def issues(self, status: str | None = None) -> list[dict[str, Any]]:
        return self._get("issues", {"status": status})["issues"]

    def usage(self, *, start: str | None = None, end: str | None = None) -> dict[str, Any]:
        return self._get("usage", {"start": start, "end": end})

    def compare(self, property: str, **filters: Any) -> dict[str, Any]:  # noqa: A002
        """Groups of events by the value of a property, with each group's numbers."""
        return self._get("compare", {**filters, "property": property})

    def brief(self, period: str = "day") -> dict[str, Any]:
        return self._get("brief", {"period": period})

    def tools(self) -> list[dict[str, Any]]:
        return self._get("tools")["tools"]

    def datasets(self) -> list[dict[str, Any]]:
        return self._get("datasets")["datasets"]

    def dataset(self, dataset_id: str) -> list[dict[str, Any]]:
        """The rows of a dataset, in the order they were added: event_id, input,
        output, model, tool_calls, indicators, properties and more."""
        text = self._get(f"datasets/{quote(dataset_id, safe='')}/export", raw=True)
        return [json.loads(line) for line in text.splitlines() if line]

    def users(self, *, q: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        return self._get("users", {"q": q, "limit": limit})["users"]

    def user(self, user_id: str) -> dict[str, Any] | None:
        try:
            return self._get(f"users/{quote(user_id, safe='')}")
        except ReadError as exc:
            if exc.status == 404:
                return None
            raise

    def conversation(self, convo_id: str) -> list[dict[str, Any]]:
        return self._get(f"conversations/{quote(convo_id, safe='')}")["events"]
