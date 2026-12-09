"""How the client behaves when the server is slow, down, or fails on one item.
Each test talks to a scripted stand-in on localhost, not to the real server."""

from __future__ import annotations

import gzip
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from unfinished_machines import Client
from unfinished_machines import client as client_module
from unfinished_machines.client import encode, sampled
from unfinished_machines.tracing import text


class StandIn:
    """Answers each POST with what `decide(path, items, raw_size)` returns: a status, a
    (status, headers) pair, or a number of seconds to hang before answering 200. Any other
    method is recorded with no items and answered 200."""

    def __init__(self, decide=None):
        self.decide = decide or (lambda path, items, size: 200)
        self.requests: list[tuple[str, list, dict]] = []
        self.verdicts: list = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                size = len(raw)
                if self.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                data = json.loads(raw)
                items = data if isinstance(data, list) else [data]
                outer.requests.append((self.path, items, dict(self.headers)))
                verdict = outer.decide(self.path, items, len(raw))
                outer.verdicts.append(verdict)
                extra = {}
                if isinstance(verdict, tuple):
                    verdict, extra = verdict
                if isinstance(verdict, float):
                    time.sleep(verdict)
                    verdict = 200
                body = json.dumps({"accepted": len(items), "wire": size}).encode()
                try:
                    self.send_response(verdict)
                    for name, value in extra.items():
                        self.send_header(name, value)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    pass

            def _other(self):
                outer.requests.append((self.path, [], dict(self.headers)))
                outer.verdicts.append(self.command)
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            do_GET = do_PUT = _other

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def delivered(self, status=200):
        return [item for (_p, items, _h), verdict in zip(self.requests, self.verdicts)
                for item in items if verdict == status]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def standin():
    s = StandIn()
    yield s
    s.close()


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch):
    monkeypatch.setattr(client_module, "RETRY_WAITS", (0.01, 0.01))


def make(standin, **options):
    return Client("um_wk_test", endpoint=standin.url, tracing=False, handle_sigterm=False,
                  **{"upload_interval": 60, **options})


def ids(items):
    return sorted(i["event_id"] for i in items)


# --- one bad item must not block the others (review finding 3) ---

def test_an_item_the_server_fails_on_does_not_block_the_rest(standin):
    standin.decide = lambda path, items, size: 500 if any(
        i["event_id"] == "bad" for i in items) else 200
    c = make(standin, max_retry_age=60)
    for name in ("a", "b", "bad", "c", "d"):
        c.track_ai("u", "chat", input="x", output="y", event_id=name)
    # A 500 may be the server's trouble: the batch is tried whole for a few rounds first.
    for _ in range(client_module.ROUNDS - 1):
        first = c.flush(timeout=10)
        assert standin.delivered() == [] and first.pending == 5 and first.dropped == 0
    c.track_ai("u", "chat", input="x", output="y", event_id="later")
    # Then it is split: the others go, and the bad one is kept, alone, without holding up
    # what came after it.
    split = c.flush(timeout=10)
    assert ids(standin.delivered()) == ["a", "b", "c", "d", "later"]
    assert split.pending == 1 and split.dropped == 0
    c.track_ai("u", "chat", input="x", output="y", event_id="after")
    again = c.flush(timeout=10)
    assert "after" in ids(standin.delivered()) and again.pending == 1
    c.shutdown(timeout=1)


def test_the_bad_item_is_kept_until_too_old_then_dropped_and_counted_once(standin):
    standin.decide = lambda path, items, size: 500
    c = make(standin, max_retry_age=0.3)
    c.track_ai("u", "chat", input="x", output="y", event_id="bad")
    first = c.flush(timeout=10)
    assert first.pending == 1 and first.dropped == 0
    time.sleep(0.4)
    second = c.flush(timeout=10)
    assert second.dropped == 1 and second.pending == 0
    posts = len(standin.requests)
    assert posts == 2 * client_module.ATTEMPTS
    c.flush()
    assert len(standin.requests) == posts                  # and never sent again
    c.shutdown()


def test_a_500_the_server_recovers_from_loses_nothing(standin):
    answers = iter([500] * 5)
    standin.decide = lambda path, items, size: next(answers, 200)
    c = make(standin, max_retry_age=60)
    for name in ("a", "b", "c"):
        c.track_ai("u", "chat", input="x", output="y", event_id=name)
    results = [c.flush(timeout=10) for _ in range(3)]
    assert results[-1].delivered and sum(r.dropped for r in results) == 0
    assert ids(standin.delivered()) == ["a", "b", "c"]
    c.shutdown()


def test_a_400_for_a_batch_is_narrowed_to_the_item(standin):
    standin.decide = lambda path, items, size: 400 if any(
        i["event_id"] == "bad" for i in items) else 200
    c = make(standin)
    for name in ("a", "bad", "b"):
        c.track_ai("u", "chat", input="x", output="y", event_id=name)
    result = c.flush(timeout=10)
    assert ids(standin.delivered()) == ["a", "b"] and result.dropped == 1 and result.pending == 0
    c.shutdown()


def test_a_wrong_key_drops_the_batch_without_splitting(standin):
    standin.decide = lambda path, items, size: 401
    c = make(standin)
    for name in ("a", "b", "c"):
        c.track_ai("u", "chat", input="x", output="y", event_id=name)
    result = c.flush(timeout=10)
    assert result.dropped == 3 and len(standin.requests) == 1
    c.shutdown()


def test_an_unreachable_server_keeps_items_until_they_are_too_old(monkeypatch):
    c = Client("um_wk_test", endpoint="http://127.0.0.1:1/v1", tracing=False,
               handle_sigterm=False, upload_interval=60, max_retry_age=0.2)
    c.track_ai("u", "chat", input="x", output="y")
    first = c.flush(timeout=2)
    assert first.pending == 1 and first.dropped == 0
    time.sleep(0.3)
    second = c.flush(timeout=2)
    assert second.pending == 0 and second.dropped == 1
    c.shutdown()


def test_values_json_cannot_hold_are_cleaned_not_resent_forever(standin):
    c = make(standin)
    c.track_ai("u", "chat", input="half \ud83d", output="y", event_id="e",
               properties={"score": float("nan"), "big": float("inf"), "ok": 1.5})
    assert c.flush(timeout=5).delivered
    item = standin.requests[0][1][0]
    assert item["ai_data"]["input"] == "half ?"
    assert item["properties"]["score"] is None and item["properties"]["big"] is None
    assert item["properties"]["ok"] == 1.5
    c.shutdown()


# --- flush keeps its promise about time (finding 4) ---

def test_flush_returns_within_its_timeout_while_the_sender_is_stuck(standin):
    standin.decide = lambda path, items, size: 8.0           # the server hangs
    c = make(standin, upload_interval=0.05)
    c.track_ai("u", "chat", input="x", output="y")
    time.sleep(0.4)                                          # the background sender is now in a request
    started = time.monotonic()
    result = c.flush(timeout=1.0)
    took = time.monotonic() - started
    assert took < 1.5, took
    assert not result and result.pending == 1
    started = time.monotonic()
    c.shutdown(timeout=0.5)
    assert time.monotonic() - started < 1.5


def test_flush_gives_up_at_the_deadline_when_it_is_the_sender(standin):
    standin.decide = lambda path, items, size: 8.0
    c = make(standin)
    c.track_ai("u", "chat", input="x", output="y")
    started = time.monotonic()
    result = c.flush(timeout=1.0)
    assert time.monotonic() - started < 1.6 and result.pending == 1
    c.shutdown(timeout=0.2)


# --- sizes (finding 7) ---

def test_batches_are_capped_by_bytes_and_compressed(standin, monkeypatch):
    monkeypatch.setattr(client_module, "MAX_BATCH_BYTES", 300_000)
    c = make(standin)
    for i in range(6):
        c.track_ai("u", "chat", input="é" * 60_000, output="y", event_id=f"big-{i}")
    assert c.flush(timeout=10).delivered
    assert len(standin.requests) == 3                        # two 120 KB items per request
    for _path, items, headers in standin.requests:
        assert len(encode(items)) <= 300_000
        assert headers.get("Content-Encoding") == "gzip"
    c.track_ai("u", "chat", input="small", output="y")
    c.flush()
    assert "Content-Encoding" not in standin.requests[-1][2]
    c.shutdown()


def test_a_413_splits_the_batch_and_drops_only_what_is_too_large(standin):
    standin.decide = lambda path, items, size: 413 if size > 50_000 else 200
    c = make(standin)
    for name, n in (("a", 10), ("huge", 80_000), ("b", 10), ("c", 30_000), ("d", 30_000)):
        c.track_ai("u", "chat", input="x" * n, output="y", event_id=name)
    result = c.flush(timeout=10)
    assert ids(standin.delivered()) == ["a", "b", "c", "d"]
    assert result.dropped == 1 and result.pending == 0
    c.shutdown()


def test_text_is_cut_between_characters():
    cut = text("a" * 9 + "😀" * 40, 30)
    cut.encode("utf-8")                                       # raises on half a pair
    assert len(cut) == 30


# --- the queue (finding 11) ---

def test_the_queue_is_capped_by_bytes_and_drops_the_oldest(standin):
    c = make(standin, max_queue_bytes=250_000)
    for i in range(5):
        c.track_ai("u", "chat", input="x" * 100_000, output="y", event_id=f"q-{i}")
    result = c.flush(timeout=10)
    assert result.dropped == 3 and ids(standin.delivered()) == ["q-3", "q-4"]
    c.shutdown()


def test_a_mask_is_applied_before_queueing_and_a_failing_mask_drops_the_field(standin):
    def mask(value):
        if value == "explode":
            raise RuntimeError("mask bug")
        return value.replace("secret", "***") if isinstance(value, str) else value

    c = make(standin, mask=mask)
    c.track_ai("u", "chat", input="my secret", output="explode", event_id="m",
               properties={"note": "secret too", "n": 3})
    turn = c.begin("u", "chat", input="a secret", event_id="p")
    turn.finish(output="explode")
    assert c.flush(timeout=5)
    by_id = {}
    for _path, items, _h in standin.requests:
        for item in items:
            by_id.setdefault(item["event_id"], []).append(item)
    event = by_id["m"][0]
    assert event["ai_data"] == {"input": "my ***"}             # the output is left out
    assert event["properties"]["note"] == "*** too" and event["properties"]["n"] == 3
    inputs = [p["ai_data"]["input"] for p in by_id["p"] if "input" in p.get("ai_data", {})]
    assert inputs == ["a ***"] and by_id["p"][-1]["is_pending"] is False
    assert all("output" not in p.get("ai_data", {}) for p in by_id["p"])
    c.shutdown()


def test_an_indicator_goes_to_the_indicators_route_with_its_fields(standin):
    c = make(standin)
    c.track_indicator("e-ind", "thumbs_down", indicator_type="feedback", sentiment="NEGATIVE",
                      comment="slow")
    c.track_indicator("e-ind", "resolved")
    assert c.flush(timeout=10)
    sent = [(p, item) for p, items, _h in standin.requests for item in items]
    assert [p for p, _ in sent] == ["/v1/indicators/track"] * 2
    first, second = (item for _p, item in sent)
    assert (first["indicator_name"], first["indicator_type"], first["sentiment"]) == (
        "thumbs_down", "feedback", "NEGATIVE")
    assert first["properties"] == {"comment": "slow"}
    assert (second["indicator_name"], second["indicator_type"]) == ("resolved", "default")
    assert not any(k.startswith("signal") for _p, item in sent for k in item)
    assert not hasattr(c, "track_signal")
    c.shutdown()


def test_sampling_decides_once_per_event(standin):
    c = make(standin, sample_rate=0.3)
    kept = [f"s-{i}" for i in range(400) if sampled(f"s-{i}", 0.3)]
    assert 80 < len(kept) < 160
    for i in range(400):
        turn = c.begin("u", "chat", input="x", event_id=f"s-{i}")
        turn.finish(output="y")
        c.track_indicator(f"s-{i}", "thumbs_up")
    assert c.flush(timeout=20)
    seen = {item["event_id"] for _p, items, _h in standin.requests for item in items}
    assert seen == set(kept)
    # crc32 of the id over 2**32: every SDK's tests hold these three.
    assert [sampled(i, 0.5) for i in ("event-1", "event-2", "événement-3")] == [True, False, True]
    c.shutdown()


def test_patches_say_when_they_were_made(standin):
    c = make(standin)
    turn = c.begin("u", "chat", input="x", event_id="seq")
    c.flush()
    turn.set_property("k", 1)
    c.flush()
    turn.finish(output="y")
    c.flush()
    made = [items[0]["sent_at"] for _p, items, _h in standin.requests]
    assert len(made) == 3 and made == sorted(set(made))
    assert all(len(m) == 27 and m.endswith("Z") and m[:2] == "20" for m in made)
    c.shutdown()


# --- process lifetime (finding 10) ---

def script(standin, body, env=None):
    return subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(body)], stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True,
        env={**os.environ, "UM_WRITE_KEY": "um_wk_test", "UM_ENDPOINT": standin.url, **(env or {})})


def test_sigterm_flushes_and_the_process_still_dies_of_it(standin):
    proc = script(standin, """
        import time
        import unfinished_machines as um
        c = um.Client(tracing=False, upload_interval=60)
        c.track_ai("u", "chat", input="x", output="y", event_id="term")
        print("ready", flush=True)
        time.sleep(30)
    """)
    assert proc.stdout.readline().strip() == "ready"
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=10) == -signal.SIGTERM
    assert ids(standin.delivered()) == ["term"]


def test_sigterm_still_reaches_the_applications_own_handler(standin):
    # The handler writes with os.write, not print: the signal may come while the script is
    # still inside print("ready"), and a second print into the same buffer from the handler
    # raises RuntimeError (reentrant call), which ends the script with 1 instead of 7.
    proc = script(standin, """
        import os, signal, sys, time
        def mine(signum, frame):
            os.write(1, b"mine\\n")
            sys.exit(7)
        signal.signal(signal.SIGTERM, mine)
        import unfinished_machines as um
        c = um.Client(tracing=False, upload_interval=60)
        c.track_ai("u", "chat", input="x", output="y", event_id="chained")
        print("ready", flush=True)
        time.sleep(30)
    """)
    assert proc.stdout.readline().strip() == "ready"
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=10) == 7
    assert proc.stdout.readline().strip() == "mine"
    assert ids(standin.delivered()) == ["chained"]


def test_on_a_serverless_runtime_events_are_sent_at_once(standin):
    proc = script(standin, """
        import time
        import unfinished_machines as um
        c = um.Client(tracing=False, upload_interval=60)
        c.track_ai("u", "chat", input="x", output="y", event_id="lambda")
        time.sleep(1.0)
        print(len(c._queue), flush=True)
        import os; os._exit(0)          # frozen: no exit hook runs
    """, env={"AWS_LAMBDA_FUNCTION_NAME": "handler"})
    assert proc.stdout.readline().strip() == "0"
    proc.wait(timeout=10)
    assert ids(standin.delivered()) == ["lambda"]
