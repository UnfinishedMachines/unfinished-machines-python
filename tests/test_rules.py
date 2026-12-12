"""The delivery rules every SDK follows: where the key may go, redirects, what is retried,
the kill switch, the failed-items directory and `resend`, spans on the client's own queue, sends after shutdown, and forks.

Each test talks to a stand-in on localhost, not to the real server, and never to another host.
"""

from __future__ import annotations

import json
import logging
import os
import stat
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import Link, Status, StatusCode
from test_delivery import StandIn, ids, make, script

from unfinished_machines import Client, ReadError, Reader, failed
from unfinished_machines import client as client_module
from unfinished_machines.addresses import allowed_url, local_host
from unfinished_machines.client import backoff
from unfinished_machines.simulate_cli import Problem
from unfinished_machines.simulate_cli import Server as SimulateServer
from unfinished_machines.simulation import Simulation
from unfinished_machines.tracing import _Outgoing

KEY = "um_wk_test"


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch):
    monkeypatch.setattr(client_module, "RETRY_WAITS", (0.01, 0.01))
    for name in ("UM_DISABLED", "UM_ALLOW_HTTP", "UM_FAILED_DIR", "UM_FAILED_DIR_MAX_MB"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def standin():
    s = StandIn()
    yield s
    s.close()


def traced(standin, **options):
    """A client with tracing on, sending to the stand-in."""
    return Client(KEY, endpoint=standin.url, handle_sigterm=False, instrument=False,
                  **{"upload_interval": 60, **options})


def spans_in(requests):
    """The spans each /traces request carried, by name, and their ids."""
    out = []
    for path, items, _headers in requests:
        if path.endswith("/traces"):
            for export in items:
                for resource in export["resourceSpans"]:
                    for scope in resource["scopeSpans"]:
                        out.extend(scope["spans"])
    return out


def attrs(pairs):
    def value(v):
        if "arrayValue" in v:
            return [value(x) for x in v["arrayValue"].get("values", [])]
        return next(iter(v.values()))
    return {p["key"]: value(p["value"]) for p in pairs}


# --- R1: the key goes over TLS, or to a local host ---

@pytest.mark.parametrize("host", ["localhost", "api.localhost", "127.0.0.1", "127.9.9.9", "::1",
                                  "[::1]", "10.1.2.3", "172.16.0.1", "172.31.255.255",
                                  "192.168.1.1", "169.254.169.254", "fd00::1", "server",
                                  "um-server", "printer.local", "um.internal"])
def test_local_hosts(host):
    assert local_host(host)


@pytest.mark.parametrize("host", ["example.com", "8.8.8.8", "172.32.0.1", "11.0.0.1",
                                  "2001:4860::8888", "api.unfinishedmachines.com", ""])
def test_hosts_that_are_not_local(host):
    assert not local_host(host)


def test_which_addresses_may_carry_the_key():
    assert allowed_url("https://api.example.com/v1")
    assert allowed_url("http://localhost:8080/v1") and allowed_url("http://server:8080/v1")
    assert not allowed_url("http://api.example.com/v1")
    assert allowed_url("http://api.example.com/v1", allow_http=True)
    assert not allowed_url("ftp://localhost/v1") and not allowed_url("https:///v1")


def test_an_http_endpoint_on_a_public_host_sends_nothing(caplog):
    with caplog.at_level(logging.ERROR, logger="unfinished_machines"):
        c = Client(KEY, endpoint="http://user:pw@example.com/v1", tracing=False,
                   handle_sigterm=False)
    assert not c.enabled
    assert c.track_ai("u", "chat", input="x", output="y") is None
    assert c.flush().delivered and not c._queue
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1 and "http://example.com/v1" in errors[0]
    assert KEY not in errors[0] and "pw" not in errors[0]


def test_http_is_allowed_for_local_hosts_and_when_asked(monkeypatch):
    for endpoint in ("http://127.0.0.1:9/v1", "http://server:8080/v1", "http://10.0.0.5/v1",
                     "http://um.internal/v1", "http://[::1]:9/v1", "https://example.com/v1"):
        assert Client(KEY, endpoint=endpoint, tracing=False, handle_sigterm=False).enabled
    assert Client(KEY, endpoint="http://example.com/v1", tracing=False, handle_sigterm=False,
                  allow_http=True).enabled
    monkeypatch.setenv("UM_ALLOW_HTTP", "1")
    assert Client(KEY, endpoint="http://example.com/v1", tracing=False,
                  handle_sigterm=False).enabled


def test_an_upload_address_over_http_to_a_public_host_is_not_used(caplog):
    # The stand-in answers the request for an upload with an http address on another host.
    # The event goes without the object, and nothing is sent to that host.
    s = StandIn()
    try:
        from unfinished_machines import uploads

        c = make(s, upload_threshold=10)
        handler = s.server.RequestHandlerClass
        original = handler.do_POST

        def do_post(self):
            if self.path.endswith("/objects"):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = json.dumps({"upload": {"url": "http://example.com/put/1"}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            original(self)

        handler.do_POST = do_post
        c.track_ai("u", "chat", input="x", output="y", event_id="att",
                   attachments=[{"type": "text", "name": "a.txt", "value": "z" * 100}])
        with caplog.at_level(logging.ERROR, logger="unfinished_machines"):
            assert c.flush(timeout=10).pending == 0
        event = s.delivered()[0]
        assert event["event_id"] == "att"
        assert event["properties"][uploads.FAILED_FLAG][0]["reason"] == "failed"
        assert event["attachments"][0]["value"] == "z" * 100      # the text stays in the event
        assert "upload address" in caplog.text
        c.shutdown()
    finally:
        s.close()


# --- R2: no redirects ---

@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_a_redirect_is_not_followed_and_counts_as_refused(standin, status, caplog):
    target = StandIn()
    try:
        port = target.server.server_address[1]
        standin.decide = lambda path, items, size: (
            status, {"Location": f"http://localhost:{port}/v1/events/track"})
        c = make(standin)
        for name in ("a", "b"):
            c.track_ai("u", "chat", input="x", output="y", event_id=name)
        with caplog.at_level(logging.ERROR, logger="unfinished_machines"):
            result = c.flush(timeout=5)
        assert result.dropped == 2 and result.pending == 0
        assert len(standin.requests) == 1                  # not retried, not split
        assert target.requests == []                       # nothing reached the other address
        assert f"status {status}" in caplog.text and "localhost" in caplog.text
        c.shutdown()
    finally:
        target.close()


# --- R3: what is retried ---

@pytest.mark.parametrize("status", [408, 425, 429, 502, 503, 504])
def test_an_outage_keeps_items_until_the_server_is_back(standin, status):
    answers = iter([status] * 4)
    standin.decide = lambda path, items, size: next(answers, 200)
    c = make(standin)
    for name in ("a", "b", "c"):
        c.track_ai("u", "chat", input="x", output="y", event_id=name)
    first = c.flush(timeout=5)
    assert first.pending == 3 and first.dropped == 0
    assert c.flush(timeout=5).delivered
    assert ids(standin.delivered()) == ["a", "b", "c"]
    c.shutdown()


def test_refusals_give_one_louder_error_then_go_quiet(standin, caplog):
    standin.decide = lambda path, items, size: 401
    c = make(standin)
    with caplog.at_level(logging.DEBUG, logger="unfinished_machines"):
        for i in range(6):
            c.track_ai("u", "chat", input="x", output="y", event_id=f"r{i}")
            assert c.flush(timeout=5).dropped == 1
    refusals = [r for r in caplog.records if "status 401" in r.getMessage()]
    loud = [r for r in refusals if "nothing will be delivered" in r.getMessage()]
    assert len(loud) == 1 and loud[0] is refusals[2]
    assert all(r.levelno == logging.ERROR for r in refusals[:3])
    assert all(r.levelno == logging.DEBUG for r in refusals[3:])
    standin.decide = lambda path, items, size: 200          # fixed: the count starts again
    c.track_ai("u", "chat", input="x", output="y")
    assert c.flush(timeout=5).delivered and c._refusals == 0
    c.shutdown()


@pytest.mark.parametrize("status", [404, 405])
def test_a_wrong_path_is_refused_at_once(standin, status):
    standin.decide = lambda path, items, size: status
    c = make(standin)
    c.track_ai("u", "chat", input="x", output="y")
    assert c.flush(timeout=5).dropped == 1 and len(standin.requests) == 1
    c.shutdown()


def test_a_422_is_narrowed_to_the_item(standin):
    standin.decide = lambda path, items, size: 422 if any(
        i["event_id"] == "bad" for i in items) else 200
    c = make(standin)
    for name in ("a", "bad", "b", "c"):
        c.track_ai("u", "chat", input="x", output="y", event_id=name)
    result = c.flush(timeout=5)
    assert ids(standin.delivered()) == ["a", "b", "c"] and result.dropped == 1
    c.shutdown()


def test_backoff_has_jitter_within_its_bounds():
    waits = [backoff(0.5, 3, 30.0) for _ in range(2000)]
    assert all(2.0 <= w <= 4.0 for w in waits)
    assert min(waits) < 2.2 and max(waits) > 3.8              # spread over the whole range
    capped = [backoff(1.0, 10, 30.0) for _ in range(500)]
    assert all(15.0 <= w <= 30.0 for w in capped)


# --- R5: nothing waits on the network after shutdown ---

def test_a_call_after_shutdown_does_not_wait_on_the_network(standin):
    c = make(standin)
    c.shutdown()
    standin.decide = lambda path, items, size: 1.0            # the server is slow
    started = time.monotonic()
    c.track_ai("u", "chat", input="x", output="y", event_id="late-1")
    turn = c.begin("u", "chat", input="x", event_id="late-2")
    turn.finish(output="y")
    assert time.monotonic() - started < 0.3

    def done():
        got = {(i["event_id"], i.get("is_pending")) for _p, items, _h in standin.requests
               for i in items}                         # answered 200 after the wait
        return ("late-1", None) in got and ("late-2", False) in got

    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not done():
        time.sleep(0.05)
    assert done()


# --- R7: the kill switch ---

@pytest.mark.parametrize("how", ["env", "option"])
def test_disabled_sends_nothing(standin, monkeypatch, caplog, how):
    if how == "env":
        monkeypatch.setenv("UM_DISABLED", "true")
    with caplog.at_level(logging.INFO, logger="unfinished_machines"):
        c = Client(KEY, endpoint=standin.url, handle_sigterm=False,
                   **({"disabled": True} if how == "option" else {}))
    assert not c.enabled and c._tracing is None
    c.track_ai("u", "chat", input="x", output="y")
    turn = c.begin("u", "chat", input="x")
    with turn.tool("t", input="x"):
        pass
    turn.finish(output="y")
    c.identify("u", {"a": 1})
    assert c.flush().delivered
    c.shutdown()
    assert standin.requests == []
    assert [r.levelno for r in caplog.records if "disabled" in r.getMessage()] == [logging.INFO]


# --- R6: what is given up on is kept on disk, and sent again ---

def test_a_refused_item_is_kept_in_the_failed_dir(standin, tmp_path, monkeypatch):
    where = tmp_path / "failed"
    monkeypatch.setenv("UM_FAILED_DIR", str(where))
    standin.decide = lambda path, items, size: 401
    c = make(standin, mask=lambda v: v.replace("secret", "***") if isinstance(v, str) else v)
    c.track_ai("u", "chat", input="my secret", output="y", event_id="kept")
    assert c.flush(timeout=5).dropped == 1
    files = os.listdir(where)
    assert len(files) == 1 and files[0].endswith("-events_track.json")
    assert stat.S_IMODE(os.stat(where).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(where / files[0]).st_mode) == 0o600
    raw = (where / files[0]).read_text()
    doc = json.loads(raw)
    assert doc["path"] == "events/track" and doc["body"][0]["event_id"] == "kept"
    assert doc["body"][0]["ai_data"]["input"] == "my ***"     # what would have been sent
    assert KEY not in raw
    c.shutdown()


def test_items_lost_at_shutdown_and_aged_out_are_kept(tmp_path):
    where = tmp_path / "failed"
    c = Client(KEY, endpoint="http://127.0.0.1:1/v1", tracing=False, handle_sigterm=False,
               upload_interval=60, max_retry_age=0.1, failed_dir=str(where))
    c.track_ai("u", "chat", input="x", output="y", event_id="aged")
    c.flush(timeout=1)
    time.sleep(0.2)
    assert c.flush(timeout=1).dropped == 1
    turn = c.begin("u", "chat", input="x", event_id="open")
    c.shutdown(timeout=0.2)
    docs = [json.loads((where / f).read_text()) for f in sorted(os.listdir(where))]
    assert [d["path"] for d in docs] == ["events/track", "events/track_partial"]
    assert docs[0]["body"][0]["event_id"] == "aged" and docs[1]["body"]["event_id"] == "open"
    del turn


def test_the_failed_dir_is_capped_by_deleting_the_oldest(standin, tmp_path, monkeypatch, caplog):
    where = tmp_path / "failed"
    monkeypatch.setenv("UM_FAILED_DIR", str(where))
    monkeypatch.setenv("UM_FAILED_DIR_MAX_MB", str(5000 / (1024 * 1024)))    # 5,000 bytes
    standin.decide = lambda path, items, size: 401
    c = make(standin)
    with caplog.at_level(logging.WARNING, logger="unfinished_machines"):
        for i in range(12):
            c.track_ai("u", "chat", input="x" * 800, output="y", event_id=f"f{i:02d}")
            c.flush(timeout=5)
            time.sleep(0.002)                                  # names start with the time
    kept = sorted(os.listdir(where))
    assert sum(os.path.getsize(where / f) for f in kept) <= 5000
    held = [json.loads((where / f).read_text())["body"][0]["event_id"] for f in kept]
    assert held[-1] == "f11" and "f00" not in held and len(held) >= 4
    assert sum("UM_FAILED_DIR is full" in r.getMessage() for r in caplog.records) == 1
    c.shutdown()


def write_file(where, name, path, body):
    where.mkdir(exist_ok=True)
    (where / name).write_text(json.dumps({"path": path, "body": body}))


def test_resend_posts_each_file_and_deletes_what_was_taken(standin, tmp_path, capsys):
    where = tmp_path / "failed"
    write_file(where, "1-a-events_track.json", "events/track",
               [{"event_id": "e1", "user_id": "u", "event": "chat"}])
    write_file(where, "2-b-indicators_track.json", "indicators/track",
               [{"event_id": "e1", "indicator_name": "thumbs_up"}])
    # As another SDK writes spans: OTLP/JSON.
    write_file(where, "3-c-traces.json", "traces", {"resourceSpans": [{"scopeSpans": [{
        "spans": [{"traceId": "ab" * 16, "spanId": "cd" * 8, "name": "s"}]}]}]})
    from unfinished_machines.__main__ import main

    assert main(["resend", str(where), "--endpoint", standin.url, "--write-key", KEY]) == 0
    assert os.listdir(where) == []
    assert [p for p, _i, _h in standin.requests] == [
        "/v1/events/track", "/v1/indicators/track", "/v1/traces"]
    assert all(h["Authorization"] == f"Bearer {KEY}" for _p, _i, h in standin.requests)
    assert "sent 3, kept 0" in capsys.readouterr().out


def test_resend_keeps_files_the_server_did_not_take(standin, tmp_path):
    where = tmp_path / "failed"
    for i in range(3):
        write_file(where, f"{i}-x-events_track.json", "events/track",
                   [{"event_id": f"e{i}", "user_id": "u", "event": "chat"}])
    write_file(where, "9-x-somewhere_else.json", "somewhere/else", [])
    standin.decide = lambda path, items, size: 503
    assert failed.resend(str(where), api_key=KEY, endpoint=standin.url, timeout=2) == 1
    assert len(os.listdir(where)) == 4
    assert len(standin.requests) == client_module.ATTEMPTS     # stops once the server is down
    standin.decide = lambda path, items, size: 200
    assert failed.resend(str(where), api_key=KEY, endpoint=standin.url) == 1
    assert os.listdir(where) == ["9-x-somewhere_else.json"]   # not a path it can send


def test_resend_refuses_an_http_endpoint_on_a_public_host(tmp_path):
    where = tmp_path / "failed"
    write_file(where, "1-a-events_track.json", "events/track", [])
    assert failed.resend(str(where), api_key=KEY, endpoint="http://example.com/v1") == 2
    assert len(os.listdir(where)) == 1


# --- R9: spans are as durable as events ---

@pytest.mark.parametrize("status,count", [(503, 2500), (500, 150)])
def test_an_outage_loses_no_spans(standin, status, count):
    # More spans than OpenTelemetry's exporter held (2,048), through an outage that it gave
    # up on after 10 seconds. Here the outage is short and the age limit long; the rule is
    # the same as for events.
    # The outage starts now, on the traces path only, and ends a second after the last span
    # was made: every span is queued while the server refuses spans.
    until = [float("inf")]

    def decide(path, items, size):
        return status if path.endswith("/traces") and time.monotonic() < until[0] else 200

    standin.decide = decide
    c = traced(standin, upload_interval=0.05, max_retry_age=60)
    turn = c.begin("u", "chat", input="x", event_id="outage")
    for i in range(count):
        turn.track_tool(f"tool-{i}", input={"n": i}, output="ok", duration_ms=1)
    turn.finish(output="done")
    until[0] = time.monotonic() + 1.0
    while time.monotonic() < until[0]:
        time.sleep(0.05)
    result = c.flush(timeout=30)
    assert result.delivered, result
    refused = [p for (p, _i, _h), v in zip(standin.requests, standin.verdicts) if v == status]
    assert "/v1/traces" in refused                            # spans did meet the outage
    names = [s["name"] for s in spans_in(
        [r for r, v in zip(standin.requests, standin.verdicts) if v == 200])]
    assert sorted(names) == sorted(f"tool-{i}.tool" for i in range(count))   # each once
    c.shutdown()


def test_spans_and_events_share_the_queue_limits(standin):
    standin.decide = lambda path, items, size: 503
    c = traced(standin, max_queue_size=50)
    turn = c.begin("u", "chat", input="x")
    for i in range(80):
        turn.track_tool(f"t{i}", input="x")
    result = c.flush(timeout=1)
    assert result.pending == 50 and result.dropped == 31        # the oldest go, counted
    c.shutdown(timeout=0.2)


def test_span_requests_are_gzipped_otlp_json(standin):
    c = traced(standin)
    turn = c.begin("u", "chat", input="x", event_id="gz")
    for i in range(5):
        turn.track_tool(f"t{i}", input="x" * 400)
    turn.finish(output="y")
    assert c.flush(timeout=5).delivered
    sent = [(p, h) for p, _i, h in standin.requests if p == "/v1/traces"]
    assert sent and all(h.get("Content-Encoding") == "gzip" for _p, h in sent)
    span = spans_in(standin.requests)[0]
    assert len(span["traceId"]) == 32 and len(span["spanId"]) == 16
    assert attrs(span["attributes"])["traceloop.association.properties.event_id"] == "gz"
    c.shutdown()


def test_the_mask_and_redaction_see_every_part_of_every_span():
    sent, lost = [], []

    def mask(value):
        if value == "explode":
            raise RuntimeError("mask bug")
        if value == "boom name":
            raise RuntimeError("mask bug")
        return value.replace("secret", "***")

    provider = TracerProvider(resource=Resource.create(
        {"service.name": "svc", "deploy.owner": "ada@example.com", "note": "a secret"}))
    outgoing = _Outgoing(sent.append, lambda: lost.append(1), redact_pii=True, mask=mask)
    provider.add_span_processor(outgoing)
    tracer = provider.get_tracer("opentelemetry.instrumentation.openai.v1")
    other = trace.SpanContext(0xAB, 0xCD, is_remote=True)
    with tracer.start_as_current_span(
            "lookup ada@example.com secret",
            attributes={"gen_ai.prompt": "my secret, mail ada@example.com",
                        "llm.list": ["secret a", "b"], "gen_ai.request.model": "secret-model",
                        "gen_ai.usage.input_tokens": 12, "fails": "explode"},
            links=[Link(other, {"note": "linked secret"})]) as span:
        span.add_event("said secret", {"text": "secret ada@example.com"})
        span.set_status(Status(StatusCode.ERROR, "secret failure for ada@example.com"))
    with tracer.start_as_current_span("boom name"):
        pass
    outgoing.release()               # a model call outside any turn is held, masked, until a flush
    assert len(sent) == 1 and lost == [1]                     # a name the mask fails on: dropped
    entry = sent[0]
    resource = attrs(entry["resource"]["attributes"])
    assert resource["deploy.owner"] == "<REDACTED_EMAIL>" and resource["note"] == "a ***"
    out = entry["scopeSpans"][0]["spans"][0]
    assert out["name"] == "lookup <REDACTED_EMAIL> ***"
    got = attrs(out["attributes"])
    assert got["gen_ai.prompt"] == "my ***, mail <REDACTED_EMAIL>"
    assert got["llm.list"] == ["*** a", "b"]
    assert got["gen_ai.request.model"] == "secret-model"      # identifies, not content
    assert got["gen_ai.usage.input_tokens"] == "12"           # OTLP/JSON carries ints as strings
    assert "fails" not in got                                 # the mask raised: left out
    assert out["events"][0]["name"] == "said ***"
    assert attrs(out["events"][0]["attributes"])["text"] == "*** <REDACTED_EMAIL>"
    assert attrs(out["links"][0]["attributes"])["note"] == "linked ***"
    assert out["links"][0]["spanId"] == format(0xCD, "016x")
    assert out["status"] == {"code": 2, "message": "*** failure for <REDACTED_EMAIL>"}


def test_the_mask_sees_instrumentation_spans_and_our_own_input_once(standin):
    def mask(value):
        return (value + "!") if isinstance(value, str) else value

    c = traced(standin, mask=mask)
    turn = c.begin("u", "chat", input="hi", event_id="m")
    with turn.tool("search", input="query"):
        pass
    with trace.get_tracer("some.instrumentation").start_as_current_span("model call") as span:
        span.set_attribute("gen_ai.prompt", "prompt")
    turn.finish(output="y")
    assert c.flush(timeout=5).delivered
    spans = {s["name"]: s for s in spans_in(standin.requests)}
    assert attrs(spans["search.tool!"]["attributes"])["traceloop.entity.input"] == "query!"
    assert attrs(spans["model call!"]["attributes"])["gen_ai.prompt"] == "prompt!"
    c.shutdown()


# --- forks ---

def test_a_forked_child_and_its_parent_each_deliver_their_own_items_once(standin):
    proc = script(standin, """
        import os, sys, time
        import unfinished_machines as um
        c = um.Client(tracing=False, upload_interval=60, handle_sigterm=False)
        turn = c.begin("u", "chat", input="x", event_id="parent-turn")   # sent by the thread
        deadline = time.monotonic() + 5
        while (c._queue or c._inflight) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert c._thread is not None and c._thread.is_alive()
        c.track_ai("u", "chat", input="x", output="y", event_id="parent-queued")  # waits
        pid = os.fork()
        if pid == 0:
            c.track_ai("u", "chat", input="x", output="y", event_id="child")
            sys.exit(0)                          # the normal exit path: atexit flushes
        c.track_ai("u", "chat", input="x", output="y", event_id="parent-after")
        turn.finish(output="y")
        _, status = os.waitpid(pid, 0)
        print("child", os.waitstatus_to_exitcode(status), flush=True)
    """, env={"PYTHONWARNINGS": "ignore"})
    out, err = proc.communicate(timeout=30)
    assert proc.returncode == 0, err
    assert "child 0" in out
    seen = [(i["event_id"], i.get("is_pending")) for i in standin.delivered()]
    assert sorted(seen, key=str) == sorted([
        ("parent-turn", True), ("parent-queued", None), ("child", None),
        ("parent-after", None), ("parent-turn", False)], key=str)


# --- every request that carries a key or token: R1 and R2 ---

class Redirector:
    """Answers every request with a 307 to `target`, and counts what it was sent."""

    def __init__(self, target):
        self.seen = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def _any(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                outer.seen.append((self.command, self.path))
                self.send_response(307)
                self.send_header("Location", target)
                self.send_header("Content-Length", "0")
                self.end_headers()

            do_GET = do_POST = _any

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def redirect():
    target = StandIn()
    r = Redirector(f"http://localhost:{target.server.server_address[1]}/elsewhere")
    yield r, target
    r.close()
    target.close()


def test_the_reader_refuses_an_http_endpoint_on_a_public_host(monkeypatch):
    with pytest.raises(ValueError, match="not https"):
        Reader("um_rk_test", endpoint="http://example.com/v1")
    Reader("um_rk_test", endpoint="http://example.com/v1", allow_http=True)
    Reader("um_rk_test", endpoint="http://server:8080/v1")
    monkeypatch.setenv("UM_ALLOW_HTTP", "1")
    Reader("um_rk_test", endpoint="http://example.com/v1")


def test_the_reader_does_not_follow_a_redirect(redirect):
    r, target = redirect
    with pytest.raises(ReadError) as caught:
        Reader("um_rk_test", endpoint=r.url).count()
    assert caught.value.status == 307 and caught.value.code == "redirect"
    assert "localhost" in str(caught.value)
    assert len(r.seen) == 1 and target.requests == []


def run_cli(*args, **env):
    return subprocess.run([sys.executable, "-m", "unfinished_machines", *args], capture_output=True,
                          text=True, timeout=60, env={**os.environ, **env})


def test_the_cli_refuses_an_http_endpoint_on_a_public_host():
    checked = run_cli("check", "--write-key", "um_wk_secret123", "--endpoint", "http://example.com/v1")
    assert checked.returncode == 2 and "not https" in checked.stderr
    assert "um_wk_secret123" not in checked.stderr + checked.stdout
    signup = run_cli("signup", "--org-name", "x", "--endpoint", "http://example.com/v1")
    assert signup.returncode == 2 and "not https" in signup.stderr
    simulate = run_cli("simulate", "--agent", "a", "--entry", "nowhere:fn",
                       "--endpoint", "http://example.com/v1", UM_READ_KEY="um_rk_secret123")
    assert simulate.returncode == 2 and "not https" in simulate.stderr
    assert "um_rk_secret123" not in simulate.stderr + simulate.stdout


def test_the_cli_does_not_follow_a_redirect(redirect):
    r, target = redirect
    checked = run_cli("check", "--write-key", "um_wk_secret123", "--endpoint", r.url)
    assert checked.returncode == 2 and "redirect" in checked.stderr
    assert "um_wk_secret123" not in checked.stderr + checked.stdout
    assert len(r.seen) == 1 and target.requests == []


def test_simulate_does_not_follow_a_redirect(redirect):
    r, target = redirect
    with pytest.raises(Problem, match="redirect"):
        SimulateServer(r.url, "um_rk_test", 5).post("simulations/client-runs", {})
    assert len(r.seen) == 1 and target.requests == []


def test_the_tools_token_goes_only_over_https_or_to_a_local_host(redirect, monkeypatch):
    def tools(url):
        body = {"input": "hi", "simulation": {"replay_id": "p", "tools_url": url, "tools_token": "t"}}
        return Simulation.from_request(body, timeout=5)

    assert not tools("http://tools.example.com/v1/simulations/tools").can_simulate_tools
    assert tools("https://tools.example.com/v1/simulations/tools").can_simulate_tools
    assert tools("http://server:8080/v1/simulations/tools").can_simulate_tools
    monkeypatch.setenv("UM_ALLOW_HTTP", "1")
    assert tools("http://tools.example.com/v1/simulations/tools").can_simulate_tools
    monkeypatch.delenv("UM_ALLOW_HTTP")
    r, target = redirect
    found = tools(r.url + "/simulations/tools").tool("search", {"q": 1})
    assert not found.matched and "redirect" in found.reason
    assert len(r.seen) == 1 and target.requests == []
