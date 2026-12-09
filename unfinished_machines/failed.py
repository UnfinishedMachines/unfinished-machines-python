"""What the client gives up on, kept on disk when UM_FAILED_DIR is set, and sent again.

    python -m unfinished_machines resend DIR      post each file again, deleting it once taken

Each file holds one request body as it would have been sent, after the mask and redaction:
`{"path": "events/track", "body": [...]}`, named `<unix-ms>-<random>-<path>.json`. All six
SDKs write the same files, so `resend` takes any of them. The files hold customer content:
they are made readable by their owner only, and the directory is capped in size, the oldest
files making room for new ones.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import secrets
import sys
import threading
import time

log = logging.getLogger("unfinished_machines")

DEFAULT_MAX_MB = 100.0


def _size(path: str) -> int:
    try:
        return os.stat(path).st_size
    except OSError:
        return 0


class Spill:
    """Writes given-up request bodies to a directory. Never raises."""

    def __init__(self, directory: str, max_mb: float = DEFAULT_MAX_MB):
        self.directory = directory
        self.max_bytes = int(max_mb * 1024 * 1024)
        self._lock = threading.Lock()
        self._used: int | None = None          # bytes in the directory, counted once
        self._warned = False

    @classmethod
    def from_env(cls, given: str | None = None) -> Spill | None:
        directory = given if given is not None else os.environ.get("UM_FAILED_DIR", "")
        if not directory.strip():
            return None
        try:
            max_mb = float(os.environ.get("UM_FAILED_DIR_MAX_MB") or DEFAULT_MAX_MB)
        except ValueError:
            max_mb = DEFAULT_MAX_MB
        return cls(directory.strip(), max(0.0, max_mb))

    def after_fork(self) -> None:
        self._lock = threading.Lock()

    def _files(self) -> list[str]:
        """The files of this format, oldest first: their names start with the time."""
        return sorted(name for name in os.listdir(self.directory)
                      if name.endswith(".json") and not name.startswith("."))

    def write(self, path: str, body: bytes) -> bool:
        """Keep one request body. False if it was not written."""
        try:
            data = b'{"path":' + json.dumps(path).encode() + b',"body":' + body + b"}"
            with self._lock:
                return self._write(path, data)
        except Exception:  # noqa: BLE001 - losing the copy must never cost the application
            log.debug("could not write to UM_FAILED_DIR", exc_info=True)
            return False

    def _write(self, path: str, data: bytes) -> bool:
        if len(data) > self.max_bytes:
            log.debug("a request body is larger than UM_FAILED_DIR_MAX_MB; not kept")
            return False
        if not os.path.isdir(self.directory):
            os.makedirs(self.directory, mode=0o700, exist_ok=True)
        if self._used is None:
            self._used = sum(_size(os.path.join(self.directory, n)) for n in self._files())
        if self._used + len(data) > self.max_bytes:
            if not self._warned:
                self._warned = True
                log.warning("UM_FAILED_DIR is full (%d MB); the oldest files are deleted to make "
                            "room", self.max_bytes // (1024 * 1024))
            # Counted again: another process may share the directory.
            files = self._files()
            sizes = [_size(os.path.join(self.directory, n)) for n in files]
            self._used = sum(sizes)
            for name, size in zip(files, sizes):
                if self._used + len(data) <= self.max_bytes:
                    break
                try:
                    os.unlink(os.path.join(self.directory, name))
                    self._used -= size
                except FileNotFoundError:
                    self._used -= size
        name = f"{int(time.time() * 1000)}-{secrets.token_hex(6)}-{path.replace('/', '_')}.json"
        temp = os.path.join(self.directory, f".{name}.tmp")
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            os.replace(temp, os.path.join(self.directory, name))
        except BaseException:
            try:
                os.unlink(temp)
            except OSError:
                pass
            raise
        self._used += len(data)
        return True


# --- resend ---

def resend(directory: str, *, api_key: str | None = None, endpoint: str | None = None,
           timeout: float = 30.0, out=None) -> int:
    """Post each file's body to its path with the configured key and endpoint, by the
    client's own rules (https, no redirects, retries). A file is deleted once the server
    takes it. Returns 0 when every file was sent, 1 when some are kept, 2 on an error."""
    from .client import PATHS, Client, encode

    out = out or sys.stdout
    if not os.path.isdir(directory):
        print(f"no such directory: {directory}", file=sys.stderr)
        return 2
    client = Client(api_key, endpoint=endpoint, tracing=False, handle_sigterm=False,
                    uploads=False, failed_dir="")
    try:
        if not client.enabled:
            print("nothing can be sent: set UM_WRITE_KEY and UM_ENDPOINT (see the log above)",
                  file=sys.stderr)
            return 2
        kinds = {path: kind for kind, path in PATHS.items()}
        names = sorted(n for n in os.listdir(directory)
                       if n.endswith(".json") and not n.startswith("."))
        sent = kept = 0
        for i, name in enumerate(names):
            where = os.path.join(directory, name)
            try:
                with open(where, "rb") as handle:
                    doc = json.loads(handle.read())
                kind = kinds.get(doc.get("path")) if isinstance(doc, dict) else None
            except (OSError, ValueError):
                kind = None
            if kind is None or "body" not in doc:
                print(f"kept {name}: not a file this command can send", file=out)
                kept += 1
                continue
            outcome = client._post(kind, encode(doc["body"]), time.monotonic() + timeout, False)
            if outcome == "ok":
                os.unlink(where)
                sent += 1
                continue
            kept += 1
            print(f"kept {name}: {_WHY.get(outcome, outcome)}", file=out)
            if outcome in ("later", "refused"):
                # The server cannot be reached or refuses the key: the rest would fare the same.
                kept += len(names) - i - 1
                break
        print(f"sent {sent}, kept {kept}", file=out)
        return 0 if kept == 0 else 1
    finally:
        client._closed = True


_WHY = {"later": "the server could not be reached or was busy; try again later",
        "refused": "the server refused the key or the address",
        "error": "the server failed on it",
        "large": "it is too large for the server",
        "bad": "the server could not read it"}


def add_parser(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser("resend", help="send again what UM_FAILED_DIR kept")
    parser.add_argument("directory", help="the UM_FAILED_DIR to send from")
    parser.add_argument("--endpoint", help="default: UM_ENDPOINT")
    parser.add_argument("--write-key", help="default: UM_WRITE_KEY")
    parser.set_defaults(run=lambda args: resend(args.directory, api_key=args.write_key,
                                                endpoint=args.endpoint))
