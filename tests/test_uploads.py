"""Attachments and long text that are uploaded as objects.

The tests in the first half run against the real server. Those in the second half need
a fault the real server does not produce (a failed or hanging upload), so they talk to a
scripted stand-in for the upload protocol.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import logging
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from unfinished_machines import Client, uploads
from unfinished_machines import client as client_module
from unfinished_machines.client import merge_patch
from unfinished_machines.tracing import MAX_TEXT

FLAG = uploads.FAILED_FLAG


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def unique(size: int = 64) -> bytes:
    """Bytes no other test has uploaded."""
    return (uuid.uuid4().bytes * (size // 16 + 1))[:size]


def stored(server, event_id, check=lambda e: True):
    got = server.until(event_id, lambda e: e.get("status") == "complete" and check(e))
    assert got is not None, "the event did not arrive"
    return got


def fetch(attachment) -> bytes:
    """The bytes of an uploaded attachment, as the server gives them back."""
    response = requests.get(attachment["url"], timeout=10)
    assert response.status_code == 200
    return response.content


def counted(client, monkeypatch):
    """Count the requests the client makes for uploads: asks (POST objects) and PUTs."""
    seen = {"ask": 0, "put": 0}
    post, put = client._session.post, client._session.put

    def counting_post(url, **kwargs):
        if url.endswith("/objects"):
            seen["ask"] += 1
        return post(url, **kwargs)

    def counting_put(url, **kwargs):
        seen["put"] += 1
        return put(url, **kwargs)

    monkeypatch.setattr(client._session, "post", counting_post)
    monkeypatch.setattr(client._session, "put", counting_put)
    return seen


# --- against the real server ---

def test_bytes_a_file_and_long_text_are_uploaded_and_read_back(server, client, tmp_path):
    image, report, policy = unique(5000), unique(3000), "Orders can be cancelled. " * 3000
    path = tmp_path / "report.pdf"
    path.write_bytes(report)
    eid = client.track_ai("user_1", "chat", input="hello", output="hi", attachments=[
        {"type": "image", "name": "shot.png", "value": image, "role": "input"},
        {"type": "text", "path": str(path)},
        {"type": "text", "name": "policy", "value": policy, "role": "context"},
        {"type": "text", "name": "short", "value": "stays in the event"},
    ])
    result = client.flush()
    assert result and result.dropped == 0
    got = stored(server, eid)
    shot, pdf, text, short = got["attachments"]
    assert shot["value"] == uploads.REF + digest(image) and shot["object_id"] == digest(image)
    assert (shot["size"], shot["content_type"], shot["role"]) == (5000, "image/png", "input")
    assert fetch(shot) == image
    assert (pdf["name"], pdf["content_type"]) == ("report.pdf", "application/pdf")
    assert fetch(pdf) == report
    assert (text["name"], text["content_type"], text["role"]) == ("policy", "text/plain", "context")
    assert fetch(text) == policy.encode()
    assert short == {"type": "text", "name": "short", "value": "stays in the event"}
    assert FLAG not in got["properties"]


def test_a_turn_keeps_the_attachments_of_all_its_patches(server, client):
    first, second = unique(2000), unique(2000)
    turn = client.begin("user_1", "agent_run", input="hi",
                        attachments=[{"type": "image", "name": "a.png", "value": first}])
    turn.add_attachments([{"type": "image", "name": "b.png", "value": bytearray(second)}])
    turn.finish(output="done")
    assert client.flush()
    got = stored(server, turn.event_id, lambda e: len(e.get("attachments") or []) == 2)
    assert [fetch(a) for a in got["attachments"]] == [first, second]
    assert got["ai_data"]["output"] == "done"


def test_bytes_the_project_has_are_not_sent_again(server, client, monkeypatch):
    data = unique(4000)
    seen = counted(client, monkeypatch)
    for _ in range(3):
        client.track_ai("user_1", "chat", input="a", output="b",
                        attachments=[{"type": "image", "value": data}])
        assert client.flush()
    assert seen == {"ask": 1, "put": 1}                 # the client remembers what it uploaded

    other = Client(server.write_key, endpoint=server.url, tracing=False)
    seen = counted(other, monkeypatch)
    eid = other.track_ai("user_1", "chat", input="a", output="b",
                         attachments=[{"type": "image", "value": data}])
    assert other.flush()
    assert seen == {"ask": 1, "put": 0}                 # and the server says when it has them
    assert fetch(stored(server, eid)["attachments"][0]) == data
    other.shutdown(timeout=5)


def test_what_the_client_remembers_is_bounded(server, client, monkeypatch):
    monkeypatch.setattr(uploads, "REMEMBERED", 2)
    for n in range(4):
        client.track_ai("user_1", "chat", input="a", output="b",
                        attachments=[{"type": "image", "value": unique(100 + n)}])
    assert client.flush()
    assert len(client._uploaded) == 2


def test_an_object_over_the_limit_is_left_out_and_the_event_still_arrives(server, client,
                                                                           monkeypatch, caplog):
    seen = counted(client, monkeypatch)
    with caplog.at_level(logging.ERROR, logger="unfinished_machines"):
        ids = [client.track_ai("user_1", "chat", input="a", output="b", properties={"plan": "pro"},
                               attachments=[{"type": "image", "name": "huge.png",
                                             "value": bytes(uploads.MAX_OBJECT_BYTES + 1)},
                                            {"type": "text", "value": "kept"}])
               for _ in range(3)]
    assert client.flush()
    for eid in ids:
        got = stored(server, eid)
        assert got["attachments"] == [{"type": "text", "value": "kept"}]
        assert got["properties"][FLAG] == [{"name": "huge.png", "reason": "too_large"}]
        assert got["properties"]["plan"] == "pro"
    assert seen == {"ask": 0, "put": 0}
    assert len([r for r in caplog.records if "attachment" in r.getMessage()]) == 1    # once per cause


def test_an_event_names_at_most_twenty_objects(server, client):
    attachments = [{"type": "image", "name": f"{n}.png", "value": unique(50 + n)} for n in range(22)]
    eid = client.track_ai("user_1", "chat", input="a", output="b", attachments=attachments)
    assert client.flush()
    got = stored(server, eid)
    assert [a["name"] for a in got["attachments"]] == [f"{n}.png" for n in range(20)]
    assert got["properties"][FLAG] == [{"name": "20.png", "reason": "too_many"},
                                       {"name": "21.png", "reason": "too_many"}]


def test_the_objects_of_one_event_have_a_limit_together(server, client, monkeypatch):
    monkeypatch.setattr(uploads, "MAX_EVENT_OBJECT_BYTES", 1000)
    eid = client.track_ai("user_1", "chat", input="a", output="b", attachments=[
        {"type": "image", "name": f"{n}.png", "value": unique(400)} for n in range(3)])
    assert client.flush()
    got = stored(server, eid)
    assert [a["name"] for a in got["attachments"]] == ["0.png", "1.png"]
    assert got["properties"][FLAG] == [{"name": "2.png", "reason": "too_many"}]


def test_a_project_that_redacts_gets_the_event_without_the_bytes(server, monkeypatch, caplog):
    if server.services is None:
        pytest.skip("needs to turn redaction on in the server's own project")
    slug = "redacts-" + uuid.uuid4().hex[:8]
    project = server.services.accounts.create_project(slug)
    server.services.accounts.set_redact_pii(project, True)
    write_key = server.services.accounts.create_key(slug, "write")
    read_key = server.services.accounts.create_key(slug, "read")
    client = Client(write_key, endpoint=server.url, tracing=False)
    seen = counted(client, monkeypatch)
    with caplog.at_level(logging.ERROR, logger="unfinished_machines"):
        attachments = [{"type": "image", "name": "shot.png", "value": unique()},
                       {"type": "text", "name": "notes", "value": "write to ann@example.com. " * 2000}]
        ids = [client.track_ai("user_1", "chat", input="hello", output="hi", attachments=attachments)
               for _ in range(2)]
        assert client.flush()
        ids.append(client.track_ai("user_1", "chat", input="hello", output="hi",
                                   attachments=attachments))
        assert client.flush()
    assert seen == {"ask": 1, "put": 0}             # refused once, then not tried for ten minutes
    assert client._uploads_paused - time.monotonic() > uploads.REFUSED_PAUSE - 30
    for eid in ids:
        got = requests.get(f"{server.url}/events/{eid}", params={"wait": 5},
                           headers={"Authorization": f"Bearer {read_key}"}, timeout=15).json()
        assert got["properties"][FLAG] == [{"name": "shot.png", "reason": "redaction_on"},
                                           {"name": "notes", "reason": "redaction_on"}]
        # The text went in the event, where the server redacts it. The bytes went nowhere.
        (notes,) = got["attachments"]
        assert notes["name"] == "notes" and "ann@example.com" not in notes["value"]
        assert notes["value"].startswith("write to <REDACTED_EMAIL>")
    assert len([r for r in caplog.records if "redaction" in r.getMessage()]) == 1
    client.shutdown(timeout=5)


def test_the_mask_runs_before_anything_is_uploaded(server):
    def mask(value):
        if isinstance(value, str):
            return value.replace("4111 1111 1111 1111", "[card]")
        if isinstance(value, bytes):
            return value.replace(b"4111 1111 1111 1111", b"[card]")
        return value

    client = Client(server.write_key, endpoint=server.url, tracing=False, mask=mask)
    long_input = "my card is 4111 1111 1111 1111. " * (MAX_TEXT // 19 + 10)    # too long masked, too
    eid = client.track_ai("user_1", "chat", input=long_input, output="ok", attachments=[
        {"type": "text", "name": "notes", "value": "card 4111 1111 1111 1111 " * 6000},
        {"type": "text", "name": "raw", "value": b"card 4111 1111 1111 1111 " * 10},
    ])
    assert client.flush()
    got = stored(server, eid)
    assert [a["name"] for a in got["attachments"]] == ["notes", "raw", "input.txt"]
    for attachment in got["attachments"]:
        body = fetch(attachment)
        assert b"[card]" in body and b"4111" not in body
    assert "4111" not in got["ai_data"]["input"]
    client.shutdown(timeout=5)


def test_text_that_is_cut_is_attached_whole(server, client):
    long_input = "é" + "i" * (MAX_TEXT + 5000)
    long_output = "o" * (MAX_TEXT + 7000)
    eid = client.track_ai("user_1", "chat", input=long_input, output="short")
    turn = client.begin("user_1", "agent_run", input="short")
    turn.finish(output=long_output)
    assert client.flush()

    got = stored(server, eid)
    assert len(got["ai_data"]["input"]) <= MAX_TEXT and got["ai_data"]["input"].startswith("éiii")
    assert "truncated" in got["ai_data"]["input"][-20:]
    (whole,) = got["attachments"]
    assert (whole["type"], whole["role"], whole["name"]) == ("text", "input", "input.txt")
    assert whole["content_type"] == "text/plain" and fetch(whole) == long_input.encode()

    got = stored(server, turn.event_id, lambda e: e.get("attachments"))
    assert len(got["ai_data"]["output"]) <= MAX_TEXT and got["ai_data"]["input"] == "short"
    (whole,) = got["attachments"]
    assert (whole["role"], whole["name"]) == ("output", "output.txt")
    assert fetch(whole) == long_output.encode()


def test_a_cut_input_or_output_says_that_it_was_cut(server, client):
    """However the text reaches the client, and with uploads on or off, a cut text ends as
    one the server cut does and its event holds `um.truncated`."""
    import unfinished_machines as um

    long_text = "t" * (MAX_TEXT + 3000)

    @um.interaction("report", input_arg="question", client=client)
    def report(user_id: str, question: str) -> str:
        return long_text

    def cut(got, role):
        value = got["ai_data"][role]
        assert len(value) == MAX_TEXT and value.endswith("…[truncated]"), value[-30:]
        assert not value.endswith("...…[truncated]") and value.startswith("tttt")
        assert got["properties"]["um.truncated"] is True

    one = client.track_ai("user_1", "chat", input="short", output=long_text, properties={"plan": "pro"})
    turn = client.begin("user_1", "agent_run", input=long_text)
    turn.finish(output="short")
    reporter = "user_" + uuid.uuid4().hex[:8]
    report(reporter, "everything")
    assert client.flush()
    got = stored(server, one, lambda e: e.get("attachments"))
    cut(got, "output")
    assert got["properties"]["plan"] == "pro" and fetch(got["attachments"][0]) == long_text.encode()
    cut(stored(server, turn.event_id, lambda e: e.get("attachments")), "input")
    got = stored(server, server.events(user_id=reporter)[0]["event_id"], lambda e: e.get("attachments"))
    cut(got, "output")
    assert fetch(got["attachments"][0]) == long_text.encode()        # the decorator's too, whole
    short = client.track_ai("user_1", "chat", input="a", output="b")
    assert client.flush()
    assert "um.truncated" not in stored(server, short)["properties"]

    plain = Client(server.write_key, endpoint=server.url, tracing=False, uploads=False)
    one = plain.track_ai("user_1", "chat", input=long_text, output="short")
    turn = plain.begin("user_1", "agent_run", input="short")
    turn.finish(output=long_text)
    assert plain.flush()
    cut(stored(server, one), "input")
    got = stored(server, turn.event_id)
    cut(got, "output")
    assert not got.get("attachments")
    plain.shutdown(timeout=5)


def test_an_event_too_large_for_the_server_is_cut_and_attached_whole(server, client):
    long_input = "é" * 400_000                        # 800 kB as UTF-8: short enough on its own,
    long_output = "o" * 700_000                       # and so is this, but together they are over 1 MiB
    eid = client.track_ai("user_1", "chat", input=long_input, output=long_output,
                          properties={"plan": "pro"})
    turn = client.begin("user_1", "agent_run", input=long_input)
    turn.finish(output=long_output)
    assert client.flush()

    got = stored(server, eid)
    for role, whole in (("input", long_input), ("output", long_output)):
        cut = got["ai_data"][role]
        assert cut.endswith(uploads.CUT) and whole.startswith(cut[:-len(uploads.CUT)])
        assert len(cut) > 200_000                     # no more is cut than has to be
    assert got["properties"][uploads.CUT_FLAG] is True and got["properties"]["plan"] == "pro"
    assert FLAG not in got["properties"]
    by_name = {a["name"]: a for a in got["attachments"]}
    assert sorted(by_name) == ["input.txt", "output.txt"]
    assert (by_name["input.txt"]["role"], by_name["output.txt"]["role"]) == ("input", "output")
    assert fetch(by_name["input.txt"]).decode() == long_input
    assert fetch(by_name["output.txt"]).decode() == long_output

    # The two halves of a turn each fit. They are sent apart, and nothing is cut.
    got = stored(server, turn.event_id, lambda e: e["ai_data"].get("output"))
    assert got["ai_data"]["input"] == long_input and got["ai_data"]["output"] == long_output
    assert uploads.CUT_FLAG not in got["properties"] and not got.get("attachments")


def test_a_data_address_is_uploaded_as_what_it_holds(server, client):
    png = unique(40_000)
    address = "data:image/png;base64," + base64.b64encode(png).decode()
    eid = client.track_ai("user_1", "chat", input="a", output="b",
                          attachments=[{"type": "image", "name": "shot", "value": address}])
    assert client.flush()
    (shot,) = stored(server, eid)["attachments"]
    assert shot["content_type"] == "image/png" and fetch(shot) == png


def test_a_file_that_cannot_be_read_does_not_cost_the_event(server, client, tmp_path):
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    eid = client.track_ai("user_1", "chat", input="a", output="b", attachments=[
        {"type": "image", "path": str(tmp_path / "missing.png")},
        {"type": "image", "path": empty},
        {"type": "image", "name": "nothing", "value": b""}])
    assert client.flush()
    got = stored(server, eid)
    assert not got.get("attachments")
    assert got["properties"][FLAG] == [{"name": "missing.png", "reason": "failed"},
                                       {"name": "empty.bin", "reason": "failed"},
                                       {"name": "nothing", "reason": "failed"}]


def test_with_uploads_off_the_event_is_what_it_was(server, monkeypatch):
    client = Client(server.write_key, endpoint=server.url, tracing=False, uploads=False)
    seen = counted(client, monkeypatch)
    long_text = "x" * 50_000
    eid = client.track_ai("user_1", "chat", input="a", output="b", attachments=[
        {"type": "text", "name": "long", "value": long_text},
        {"type": "image", "name": "shot.png", "value": b"bytes"}])
    cut = client.track_ai("user_1", "chat", input="i" * (MAX_TEXT + 100), output="b")
    turn = client.begin("user_1", "agent_run", input="hi")
    turn.finish(output="o" * (MAX_TEXT + 100))
    assert client.flush()
    got = stored(server, eid)
    assert got["attachments"] == [{"type": "text", "name": "long", "value": long_text}]
    assert got["properties"][FLAG] == [{"name": "shot.png", "reason": "uploads_off"}]
    got = stored(server, cut)
    assert len(got["ai_data"]["input"]) == MAX_TEXT and not got.get("attachments")
    got = stored(server, turn.event_id)
    assert len(got["ai_data"]["output"]) == MAX_TEXT and not got.get("attachments")
    assert seen == {"ask": 0, "put": 0}
    client.shutdown(timeout=5)


def test_a_client_that_redacts_uploads_text_redacted_and_no_bytes(server):
    client = Client(server.write_key, endpoint=server.url, tracing=False, redact_pii=True)
    eid = client.track_ai("user_1", "chat", input="a", output="b", attachments=[
        {"type": "text", "name": "notes", "value": "write to ann@example.com. " * 2000},
        {"type": "image", "name": "shot.png", "value": b"cannot be redacted"}])
    assert client.flush()
    got = stored(server, eid)
    (notes,) = got["attachments"]
    assert b"ann@example.com" not in fetch(notes) and b"<REDACTED_EMAIL>" in fetch(notes)
    assert got["properties"][FLAG] == [{"name": "shot.png", "reason": "redaction_on"}]
    client.shutdown(timeout=5)


# --- against a stand-in, for the faults ---

class StandIn:
    """The upload protocol and the event endpoints, scripted. `ask(body)` and `put(n)` give
    each answer: a status, or a number of seconds to hang before answering 200."""

    def __init__(self):
        self.calls: list[str] = []                    # "ask", "put", "event", in order
        self.puts: list[tuple[dict, bytes]] = []      # headers and body of each PUT
        self.asks: list[dict] = []
        self.events: list[dict] = []
        self.objects: dict[str, bytes] = {}
        self.ask = lambda body: 200
        self.put = lambda n: 200
        self.plain = None                             # what a server without uploads answers with 200
        self.code = "unavailable"
        self.more_headers: dict[str, str] = {}
        self.release = threading.Event()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def _body(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                return gzip.decompress(raw) if self.headers.get("Content-Encoding") == "gzip" else raw

            def _answer(self, status, body):
                data = json.dumps(body).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass

            def _verdict(self, verdict):
                if isinstance(verdict, float):
                    outer.release.wait(verdict)
                    return 200
                return verdict

            def do_POST(self):
                raw = self._body()
                if self.path != "/v1/objects":
                    data = json.loads(raw)
                    items = data if isinstance(data, list) else [data]
                    outer.calls.append("event")
                    outer.events.extend(items)
                    return self._answer(200, {"accepted": len(items)})
                body = json.loads(raw)
                outer.calls.append("ask")
                outer.asks.append({"body": body, "headers": dict(self.headers)})
                status = self._verdict(outer.ask(body))
                if status != 200:
                    return self._answer(status, {"error": {"code": outer.code, "message": "no"}})
                if outer.plain is not None:
                    return self._answer(200, outer.plain)
                out = {"object_id": body["sha256"], "ref": uploads.REF + body["sha256"],
                       "size": body["size"], "content_type": body["content_type"]}
                if body["sha256"] in outer.objects:
                    return self._answer(200, {**out, "uploaded": True})
                self._answer(200, {**out, "uploaded": False, "upload": {
                    "method": "PUT", "url": f"{outer.root}/up/{body['sha256']}?sig=abc",
                    "headers": {"Content-Type": body["content_type"], **outer.more_headers}}})

            def do_PUT(self):
                raw = self._body()
                outer.calls.append("put")
                outer.puts.append((dict(self.headers), raw))
                status = self._verdict(outer.put(len(outer.puts)))
                if status == 200:
                    outer.objects[self.path.split("/")[-1].split("?")[0]] = raw
                self._answer(status, {})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.root = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.url = self.root + "/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def failed(self, event_id=None):
        return [e["properties"].get(FLAG) for e in self.events
                if event_id is None or e["event_id"] == event_id]

    def close(self):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def standin(monkeypatch):
    monkeypatch.setattr(uploads, "WAITS", (0.01, 0.01))
    s = StandIn()
    yield s
    s.close()


def make(standin, **options):
    options = {"tracing": False, "upload_interval": 60.0, "handle_sigterm": False, **options}
    return Client("um_wk_test_key", endpoint=standin.url, **options)


def test_a_failed_upload_starts_again_from_the_request(standin):
    standin.put = lambda n: 500 if n == 1 else 200
    client = make(standin)
    data = unique(3000)
    eid = client.track_ai("u", "chat", input="a", output="b",
                          attachments=[{"type": "image", "name": "a.png", "value": data}])
    assert client.flush()
    assert standin.calls == ["ask", "put", "ask", "put", "event"]     # the event goes last
    (event,) = standin.events
    assert event["event_id"] == eid and FLAG not in event["properties"]
    assert event["attachments"] == [{"type": "image", "name": "a.png", "value": uploads.REF + digest(data)}]
    assert standin.objects == {digest(data): data}
    client.shutdown(timeout=2)


def test_the_caller_may_reuse_its_buffer(standin):
    client = make(standin)
    buffer = bytearray(unique(3000))
    data = bytes(buffer)
    client.track_ai("u", "chat", input="a", output="b", attachments=[
        {"type": "image", "name": "a.png", "value": buffer},
        {"type": "image", "name": "b.png", "value": memoryview(buffer)[:1000]}])
    buffer[:] = bytes(len(buffer))                    # the bytes are sent only now
    assert client.flush()
    assert standin.objects == {digest(data): data, digest(data[:1000]): data[:1000]}
    client.shutdown(timeout=2)


def test_the_upload_is_sent_as_the_server_says_and_without_the_key(standin):
    standin.more_headers = {"x-amz-checksum-sha256": "abc=", "x-amz-meta-kind": "test"}
    client = make(standin)
    data = unique(3000)
    client.track_ai("u", "chat", input="a", output="b",
                    attachments=[{"type": "image", "name": "a.png", "value": data}])
    assert client.flush()
    ask = standin.asks[0]
    assert ask["headers"]["Authorization"] == "Bearer um_wk_test_key"
    assert ask["body"] == {"sha256": digest(data), "size": 3000, "content_type": "image/png"}
    (headers, body), = standin.puts
    lower = {k.lower(): v for k, v in headers.items()}
    assert "authorization" not in lower and "content-encoding" not in lower
    assert "um_wk_test_key" not in json.dumps(headers)
    assert lower["content-type"] == "image/png" and lower["content-length"] == "3000"
    assert lower["x-amz-checksum-sha256"] == "abc=" and lower["x-amz-meta-kind"] == "test"
    assert body == data
    client.shutdown(timeout=2)


def test_an_upload_that_never_works_does_not_cost_the_event(standin, caplog):
    standin.put = lambda n: 500
    client = make(standin)
    with caplog.at_level(logging.ERROR, logger="unfinished_machines"):
        first = client.track_ai("u", "chat", input="a", output="b", attachments=[
            {"type": "image", "name": "a.png", "value": unique()},
            {"type": "image", "name": "b.png", "value": unique()},
            {"type": "text", "value": "kept"}])
        result = client.flush()
        assert result and result.dropped == 0
    # Three attempts for the first object. The second is not tried: an upload has just
    # failed, and what is behind it is not made to wait for the same failure.
    assert standin.calls == ["ask", "put"] * 3 + ["event"]
    assert standin.failed(first) == [[{"name": "a.png", "reason": "failed"},
                                      {"name": "b.png", "reason": "failed"}]]
    assert standin.events[0]["attachments"] == [{"type": "text", "value": "kept"}]
    assert len([r for r in caplog.records if "could not be uploaded" in r.getMessage()]) == 1
    assert "um_wk_test_key" not in caplog.text
    # And no upload is tried for a minute.
    assert uploads.FAILURE_PAUSE - 10 < client._uploads_paused - time.monotonic() <= uploads.FAILURE_PAUSE
    client.shutdown(timeout=2)


def test_a_store_that_hangs_costs_one_wait_and_no_event(standin, monkeypatch):
    monkeypatch.setattr(uploads, "SECONDS", 1.0)
    monkeypatch.setattr(uploads, "EVENT_SECONDS", 1.0)
    monkeypatch.setattr(uploads, "FAILURE_PAUSE", 1.5)
    standin.put = lambda n: 30.0                      # the store takes the bytes and never answers
    client = make(standin)
    notes = "n" * 50_000

    def burst(count):
        ids = []
        for n in range(count):
            with_objects = n % 2 == 0
            ids.append(client.track_ai("u", "chat", input=f"turn {n}", output="b", attachments=[
                {"type": "image", "name": "a.png", "value": unique()},
                {"type": "image", "name": "b.png", "value": unique()},
                {"type": "text", "name": "notes", "value": notes}] if with_objects else None))
        return ids

    ids = burst(24)
    started = time.monotonic()
    result = client.flush(timeout=30)
    took = time.monotonic() - started
    assert result and result.dropped == 0
    assert [e["event_id"] for e in standin.events] == ids     # every event, in order
    # One object was tried, for as long as one event may wait: not each of the 36 objects.
    assert 0.9 < took < 2.5
    assert standin.calls.count("ask") == 1 and standin.calls.count("put") == 1
    for n, event in enumerate(standin.events):
        if n % 2:
            assert "attachments" not in event and FLAG not in event["properties"]
        else:
            # Text is in the event, as before there were uploads; the bytes are left out.
            assert event["attachments"] == [{"type": "text", "name": "notes", "value": notes}]
            assert event["properties"][FLAG] == [{"name": name, "reason": "failed"}
                                                 for name in ("a.png", "b.png", "notes")]
    paused = client._uploads_paused - time.monotonic()
    assert 0.5 < paused <= 1.5

    # While it lasts nothing is asked or hashed.
    burst(4)
    assert client.flush(timeout=30)
    assert standin.calls.count("ask") == 1 and len(standin.events) == 28

    # The first upload after the pause fails too: the next pause is twice as long.
    time.sleep(max(0.0, client._uploads_paused - time.monotonic()) + 0.05)
    burst(2)
    assert client.flush(timeout=30)
    assert standin.calls.count("ask") == 2 and len(standin.events) == 30
    assert 2.0 < client._uploads_paused - time.monotonic() <= 3.0

    # The store is well again. After the pause uploads go on, and the next pause would be short.
    standin.put = lambda n: 200
    standin.release.set()
    time.sleep(max(0.0, client._uploads_paused - time.monotonic()) + 0.05)
    (eid, _plain) = burst(2)
    assert client.flush(timeout=30)
    event = standin.events[30]
    assert event["event_id"] == eid and FLAG not in event["properties"]
    assert all(a["value"].startswith(uploads.REF) for a in event["attachments"])
    assert client._upload_failures == 0
    client.shutdown(timeout=2)


def test_one_event_waits_for_its_uploads_once_not_once_per_object(standin, monkeypatch):
    monkeypatch.setattr(uploads, "EVENT_SECONDS", 1.0)
    standin.put = lambda n: 0.35                      # slow, but it works
    client = make(standin)
    names = [f"{n}.png" for n in range(6)]
    eid = client.track_ai("u", "chat", input="a", output="b", attachments=[
        {"type": "image", "name": name, "value": unique()} for name in names])
    started = time.monotonic()
    assert client.flush(timeout=30)
    assert 0.9 < time.monotonic() - started < 1.8     # not six times 0.35 seconds
    (event,) = standin.events
    assert [a["name"] for a in event["attachments"]] == names[:2]
    assert standin.failed(eid) == [[{"name": name, "reason": "failed"} for name in names[2:]]]
    assert standin.calls.count("ask") == 3            # the third ran out of time; the rest were not tried
    client.shutdown(timeout=2)


def test_bytes_the_project_has_do_not_end_the_pause(standin, monkeypatch):
    monkeypatch.setattr(uploads, "SECONDS", 0.5)
    monkeypatch.setattr(uploads, "FAILURE_PAUSE", 1.0)
    standin.put = lambda n: 30.0                      # the store cannot be reached
    have = unique()
    standin.objects[digest(have)] = have              # another process uploaded these earlier
    client = make(standin)
    client.track_ai("u", "chat", input="a", output="b",
                    attachments=[{"type": "image", "name": "a.png", "value": unique()}])
    assert client.flush(timeout=30)
    assert 0.5 < client._uploads_paused - time.monotonic() <= 1.0

    # After the pause the server says it has the first object: no bytes are sent for it. That
    # the server answers says nothing about the store, so the pause after the next failure
    # is twice as long, not as short as the first.
    time.sleep(max(0.0, client._uploads_paused - time.monotonic()) + 0.05)
    eid = client.track_ai("u", "chat", input="a", output="b", attachments=[
        {"type": "image", "name": "have.png", "value": have},
        {"type": "image", "name": "new.png", "value": unique()}])
    assert client.flush(timeout=30)
    event = standin.events[1]
    assert event["attachments"] == [{"type": "image", "name": "have.png",
                                     "value": uploads.REF + digest(have)}]
    assert standin.failed(eid) == [[{"name": "new.png", "reason": "failed"}]]
    assert (standin.calls.count("ask"), standin.calls.count("put")) == (3, 2)
    assert 1.5 < client._uploads_paused - time.monotonic() <= 2.0
    assert client._upload_failures == 2
    client.shutdown(timeout=2)


def test_an_error_in_the_upload_code_does_not_cost_the_event(standin, monkeypatch):
    client = make(standin)
    monkeypatch.setattr(client, "_upload_once", lambda upload, left: 1 / 0)
    eid = client.track_ai("u", "chat", input="a", output="b",
                          attachments=[{"type": "image", "name": "a.png", "value": unique()}])
    result = client.flush()
    assert result and result.dropped == 0
    assert standin.failed(eid) == [[{"name": "a.png", "reason": "failed"}]]
    client.shutdown(timeout=2)


def test_answers_that_will_not_change_are_not_asked_for_again(standin):
    standin.ask = lambda body: 413
    client = make(standin)
    client.track_ai("u", "chat", input="a", output="b",
                    attachments=[{"type": "image", "name": "a.png", "value": unique()}])
    assert client.flush()
    assert standin.calls == ["ask", "event"]
    assert standin.failed() == [[{"name": "a.png", "reason": "too_large"}]]

    # A project that redacts takes no uploads. Text goes in the event, where the server
    # redacts it; bytes cannot go there.
    standin.ask, standin.code = (lambda body: 403), "redaction_on"
    notes = "n" * 50_000
    for name in ("b.png", "c.png", "d.png"):
        client.track_ai("u", "chat", input="a", output="b", attachments=[
            {"type": "text", "name": "notes", "value": notes},
            {"type": "image", "name": name, "value": unique()}])
        assert client.flush()
    assert standin.calls == ["ask", "event", "ask", "event", "event", "event"]   # asked once
    for event, name in zip(standin.events[1:], ("b.png", "c.png", "d.png")):
        assert event["attachments"] == [{"type": "text", "name": "notes", "value": notes}]
        assert event["properties"][FLAG] == [{"name": "notes", "reason": "redaction_on"},
                                             {"name": name, "reason": "redaction_on"}]
    assert client._uploads_paused - time.monotonic() > uploads.REFUSED_PAUSE - 30
    client.shutdown(timeout=2)


@pytest.mark.parametrize("old", [404, 405, 501, {"accepted": 1}])
def test_a_server_from_before_uploads_gets_text_in_the_event_as_it_always_did(
        standin, monkeypatch, caplog, old):
    hashed = []

    class Recording:
        @staticmethod
        def sha256(data=b""):
            hashed.append(len(data))
            return hashlib.sha256(data)

    monkeypatch.setattr(client_module, "hashlib", Recording)
    if isinstance(old, int):
        standin.ask = lambda body: old                # it has no such route
    else:
        standin.plain = old                           # or it answers every route alike
    client = make(standin)
    notes = "n" * 50_000
    with caplog.at_level(logging.ERROR, logger="unfinished_machines"):
        for _ in range(5):
            client.track_ai("u", "chat", input="a", output="b", properties={"plan": "pro"},
                            attachments=[{"type": "text", "name": "notes", "value": notes},
                                         {"type": "image", "name": "shot.png", "value": unique()}])
            assert client.flush()
        client.track_ai("u", "chat", input="i" * (MAX_TEXT + 100), output="b")
        result = client.flush()
    assert result and result.dropped == 0
    # One question, no retry, and then nothing is asked or hashed for ten minutes.
    assert standin.calls == ["ask"] + ["event"] * 6
    assert hashed == [50_000]
    assert client._uploads_paused - time.monotonic() > uploads.REFUSED_PAUSE - 30
    for event in standin.events[:5]:
        assert event["attachments"] == [{"type": "text", "name": "notes", "value": notes}]
        assert event["properties"]["plan"] == "pro"
        assert event["properties"][FLAG] == [{"name": "notes", "reason": "unsupported"},
                                             {"name": "shot.png", "reason": "unsupported"}]
    cut = standin.events[5]
    assert len(cut["ai_data"]["input"]) == MAX_TEXT and "attachments" not in cut
    assert cut["properties"][FLAG] == [{"name": "input.txt", "reason": "unsupported"}]
    assert len([r for r in caplog.records if "does not take uploads" in r.getMessage()]) == 1
    client.shutdown(timeout=2)


def test_text_that_cannot_be_uploaded_stays_in_the_event(standin):
    standin.put = lambda n: 500
    client = make(standin)
    notes = "é" + "n" * 50_000
    address = "data:image/png;base64," + base64.b64encode(unique(40_000)).decode()
    eid = client.track_ai("u", "chat", input="a", output="b", attachments=[
        {"type": "text", "name": "notes", "value": notes, "content_type": "text/markdown"},
        {"type": "image", "name": "shot", "value": address},
        {"type": "image", "name": "raw.png", "value": unique()}])
    long = client.track_ai("u", "chat", input="i" * (MAX_TEXT + 100), output="b")
    result = client.flush()
    assert result and result.dropped == 0
    assert standin.calls == ["ask", "put"] * 3 + ["event"]
    event, cut = standin.events
    # Text is where it was before there were uploads. Bytes, and the whole of a cut input,
    # have no place in the event.
    assert event["attachments"] == [{"type": "text", "name": "notes", "value": notes},
                                    {"type": "image", "name": "shot", "value": address}]
    assert standin.failed(eid) == [[{"name": n, "reason": "failed"}
                                    for n in ("notes", "shot", "raw.png")]]
    assert uploads.CUT_FLAG not in event["properties"]
    assert len(cut["ai_data"]["input"]) == MAX_TEXT and "attachments" not in cut
    assert standin.failed(long) == [[{"name": "input.txt", "reason": "failed"}]]
    client.shutdown(timeout=2)


def test_over_a_limit_text_stays_in_the_event_and_bytes_do_not(standin, monkeypatch):
    monkeypatch.setattr(uploads, "MAX_EVENT_OBJECTS", 2)
    client = make(standin)
    notes = "n" * 50_000
    first = client.track_ai("u", "chat", input="a", output="b", attachments=[
        {"type": "image", "name": "a.png", "value": unique()},
        {"type": "image", "name": "b.png", "value": unique()},
        {"type": "text", "name": "notes", "value": notes},
        {"type": "image", "name": "c.png", "value": unique()}])
    monkeypatch.setattr(uploads, "MAX_OBJECT_BYTES", 40_000)
    second = client.track_ai("u", "chat", input="a", output="b",
                             attachments=[{"type": "text", "name": "notes", "value": notes}])
    assert client.flush()
    one, two = standin.events
    assert [a["name"] for a in one["attachments"]] == ["a.png", "b.png", "notes"]
    assert one["attachments"][2]["value"] == notes
    assert standin.failed(first) == [[{"name": "notes", "reason": "too_many"},
                                      {"name": "c.png", "reason": "too_many"}]]
    assert two["attachments"] == [{"type": "text", "name": "notes", "value": notes}]
    assert standin.failed(second) == [[{"name": "notes", "reason": "too_large"}]]
    client.shutdown(timeout=2)


def test_a_busy_server_is_asked_again(standin):
    answers = iter([503, 429, 200])
    standin.ask = lambda body: next(answers)
    client = make(standin)
    client.track_ai("u", "chat", input="a", output="b",
                    attachments=[{"type": "image", "name": "a.png", "value": unique()}])
    assert client.flush()
    assert standin.calls == ["ask", "ask", "ask", "put", "event"]
    assert standin.failed() == [None]
    client.shutdown(timeout=2)


def test_a_flush_returns_on_time_while_an_upload_hangs(standin):
    standin.put = lambda n: 30.0 if n == 1 else 200
    client = make(standin)
    data = unique(3000)
    client.track_ai("u", "chat", input="a", output="b",
                    attachments=[{"type": "image", "name": "a.png", "value": data}])
    client.track_ai("u", "chat", input="later", output="b")
    started = time.monotonic()
    result = client.flush(timeout=1.0)
    assert time.monotonic() - started < 2.5
    assert not result and result.pending == 2 and result.timed_out
    assert standin.events == []                       # the event waits for its object

    standin.release.set()                             # the store answers again
    result = client.flush(timeout=10)
    assert result and result.pending == 0
    assert [e["ai_data"]["input"] for e in standin.events] == ["a", "later"]
    assert standin.events[0]["attachments"][0]["value"] == uploads.REF + digest(data)
    assert standin.failed() == [None, None]
    client.shutdown(timeout=2)


def test_shutdown_sends_the_event_without_an_upload_that_hangs(standin):
    standin.put = lambda n: 30.0
    client = make(standin)
    eid = client.track_ai("u", "chat", input="a", output="b",
                          attachments=[{"type": "image", "name": "a.png", "value": unique()}])
    client.track_ai("u", "chat", input="later", output="b")
    started = time.monotonic()
    result = client.shutdown(timeout=2.0)
    assert time.monotonic() - started < 3.0
    # Uploads had the first half of the time; then the events went without what was missing.
    assert result and result.dropped == 0
    assert [e["ai_data"]["input"] for e in standin.events] == ["a", "later"]
    assert standin.failed(eid) == [[{"name": "a.png", "reason": "failed"}]]


def test_where_the_process_may_be_frozen_an_upload_that_hangs_does_not_hold_the_event(standin):
    standin.put = lambda n: 30.0
    client = make(standin, immediate=True, flush_timeout=1.0)
    started = time.monotonic()
    eid = client.track_ai("u", "chat", input="a", output="b",
                          attachments=[{"type": "image", "name": "a.png", "value": unique()}])
    while not standin.events and time.monotonic() - started < 10:
        time.sleep(0.02)
    assert time.monotonic() - started < 2.5           # half of flush_timeout, then the event
    assert standin.failed(eid) == [[{"name": "a.png", "reason": "failed"}]]
    client.shutdown(timeout=2)


def test_an_object_is_given_up_on_after_its_time(standin, monkeypatch):
    monkeypatch.setattr(uploads, "SECONDS", 0.5)
    standin.put = lambda n: 30.0
    client = make(standin)
    eid = client.track_ai("u", "chat", input="a", output="b", attachments=[
        {"type": "image", "name": "a.png", "value": unique()},
        {"type": "image", "name": "b.png", "value": unique()}])
    started = time.monotonic()
    assert client.flush(timeout=10)
    assert time.monotonic() - started < 3.0
    # The second object is not tried: the store has just held the sender for half a second.
    assert standin.calls == ["ask", "put", "event"]
    assert standin.failed(eid) == [[{"name": "a.png", "reason": "failed"},
                                    {"name": "b.png", "reason": "failed"}]]
    assert client._uploads_paused - time.monotonic() > uploads.FAILURE_PAUSE - 10
    client.shutdown(timeout=2)


def test_nothing_is_hashed_or_sent_in_the_callers_thread(standin, monkeypatch):
    threads = set()

    class Recording:
        @staticmethod
        def sha256(data=b""):
            threads.add(threading.current_thread().name)
            return hashlib.sha256(data)

    monkeypatch.setattr(client_module, "hashlib", Recording)
    standin.ask = lambda body: 1.0                     # a slow server
    client = make(standin, immediate=True)
    started = time.monotonic()
    client.track_ai("u", "chat", input="a", output="b",
                    attachments=[{"type": "image", "name": "a.png", "value": unique(200_000)}])
    turn = client.begin("u", "agent_run", input="hi",
                        attachments=[{"type": "image", "name": "b.png", "value": unique(200_000)}])
    turn.finish(output="done")
    assert time.monotonic() - started < 0.5            # the calls did not wait for the server
    deadline = time.monotonic() + 10
    while len(standin.events) < 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert threads == {"um-sender"}
    assert len(standin.objects) == 2
    client.shutdown(timeout=2)


def test_a_sampled_out_event_uploads_nothing(standin):
    client = make(standin, sample_rate=0.0)
    client.track_ai("u", "chat", input="a", output="b",
                    attachments=[{"type": "image", "value": unique()}])
    turn = client.begin("u", "agent_run", input="hi", attachments=[{"type": "image", "value": unique()}])
    turn.finish(output="done")
    assert client.flush()
    assert standin.calls == []
    client.shutdown(timeout=2)


def test_a_full_queue_drops_attachment_bytes_before_events(standin, caplog):
    client = make(standin, max_queue_bytes=100_000)
    with caplog.at_level(logging.ERROR, logger="unfinished_machines"):
        ids = [client.track_ai("u", "chat", input="a", output="b",
                               attachments=[{"type": "image", "name": f"{n}.png", "value": unique(60_000)}])
               for n in range(3)]
    assert client._queued_bytes <= 100_000 and len(client._queue) == 3
    result = client.flush()
    assert result and result.dropped == 0              # no event was lost
    assert [e["event_id"] for e in standin.events] == ids
    assert standin.failed() == [[{"name": "0.png", "reason": "failed"}],
                                [{"name": "1.png", "reason": "failed"}], None]
    assert len(standin.objects) == 1
    assert len([r for r in caplog.records if "queue is full" in r.getMessage()]) == 1
    client.shutdown(timeout=2)


def test_a_full_queue_keeps_text_with_its_event(standin):
    client = make(standin, max_queue_bytes=100_000)
    ids = [client.track_ai("u", "chat", input="a", output="b",
                           attachments=[{"type": "text", "name": "notes", "value": str(n) * 60_000}])
           for n in range(3)]
    result = client.flush()
    # Text is part of its event. As before there were uploads, it is the oldest events that go.
    assert result.dropped == 2
    (event,) = standin.events
    assert event["event_id"] == ids[2] and FLAG not in event["properties"]
    assert event["attachments"][0]["value"].startswith(uploads.REF)
    client.shutdown(timeout=2)


def test_text_that_goes_back_into_the_event_is_cut_to_fit(standin):
    standin.ask = lambda body: 404                    # a server from before uploads
    client = make(standin)
    big = "é" * 900_000                               # 1.8 MB as UTF-8
    eid = client.track_ai("u", "chat", input="i" * 300_000, output="b", attachments=[
        {"type": "text", "name": "notes", "value": big},
        {"type": "text", "name": "short", "value": "kept"}])
    assert client.flush()
    (event,) = standin.events
    assert len(json.dumps(event, ensure_ascii=False, separators=(",", ":")).encode()) <= 1024 * 1024
    notes, short = event["attachments"]
    # Only the tail of the text is lost, and the event says so.
    assert notes["value"].endswith(uploads.CUT) and big.startswith(notes["value"][:-len(uploads.CUT)])
    assert len(notes["value"]) > 300_000
    assert short == {"type": "text", "name": "short", "value": "kept"}
    assert event["ai_data"]["input"] == "i" * 300_000
    assert event["properties"][uploads.CUT_FLAG] is True
    assert standin.failed(eid) == [[{"name": "notes", "reason": "unsupported"}]]
    client.shutdown(timeout=2)


def test_patches_are_merged_only_while_the_result_fits(standin):
    client = make(standin)
    turn = client.begin("u", "agent_run", input="hi")
    assert client.flush()
    turn.set_property("plan", "pro")                  # these wait in the queue,
    turn.set_input("i" * 600_000)
    turn.finish(output="o" * 600_000)                 # and are sent with this one
    assert client.flush()
    sizes = [len(json.dumps(e, ensure_ascii=False)) for e in standin.events]
    assert len(sizes) == 3 and max(sizes) < 1024 * 1024
    _begin, first, second = standin.events
    assert first["properties"]["plan"] == "pro" and first["ai_data"]["input"] == "i" * 600_000
    assert second["ai_data"] == {"output": "o" * 600_000} and second["is_pending"] is False
    assert all(uploads.CUT_FLAG not in e.get("properties", {}) for e in standin.events)
    client.shutdown(timeout=2)


def test_merged_patches_keep_every_lost_attachment():
    lost = lambda name: {"properties": {FLAG: [{"name": name, "reason": "failed"}]}}  # noqa: E731
    merged = merge_patch(lost("a.png"), lost("b.png"))
    assert merged["properties"][FLAG] == [{"name": "a.png", "reason": "failed"},
                                          {"name": "b.png", "reason": "failed"}]
