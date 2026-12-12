import json
import logging
import os
import signal
import socket
import subprocess
import sys
import textwrap
import time
import uuid

import pytest

from unfinished_machines import Client
from unfinished_machines.client import merge_patch


def test_track_ai(server, client):
    eid = client.track_ai("user_1", "chat_message", input="hello", output="hi", model="m-1",
                          convo_id="c1", properties={"plan": "pro"},
                          tool_calls=[{"name": "search", "input": "q", "output": "r"}])
    assert client.flush()
    got = server.event(eid)
    assert got["status"] == "complete"
    assert got["ai_data"] == {"input": "hello", "output": "hi", "model": "m-1", "convo_id": "c1",
                              "tool_calls": [{"name": "search", "input": "q", "output": "r"}]}
    assert got["properties"]["plan"] == "pro"
    assert got["properties"]["$context"]["library"]["name"] == "unfinished-machines-python"


def test_feature_flags_go_with_the_event(server, client):
    eid = client.track_ai("user_1", "chat_message", input="hello", output="hi",
                          feature_flags={"new_prompt": True})
    turn = client.begin("user_1", "agent_run", input="hi", feature_flags={"model_tier": "large"})
    turn.finish(output="done")
    assert client.flush()
    assert server.event(eid)["properties"]["flag.new_prompt"] is True
    assert server.event(turn.event_id)["properties"]["feature_flags"] == {"model_tier": "large"}


def test_begin_finish_with_tool_spans(server, client):
    turn = client.begin("user_1", "agent_run", input="book a flight", convo_id="c9")
    seen = server.until(turn.event_id, lambda e: True)
    assert seen["status"] == "pending" and seen["ai_data"]["input"] == "book a flight"

    with turn.tool("search_flights", input={"to": "SFO"}) as call:
        call.set_output(["UA 1", "AA 2"])
    with pytest.raises(RuntimeError), turn.tool("pay", input="card"):
        raise RuntimeError("declined")
    turn.track_tool("lookup", input="x", output="y", duration_ms=250)
    turn.set_property("steps", 3)
    turn.set_model("m-2")
    turn.finish(output="booked UA 1")
    result = client.flush()
    assert result and result.dropped == 0

    got = server.until(turn.event_id, lambda e: e["status"] == "complete" and len(e["spans"]) == 3)
    assert got["status"] == "complete"
    assert got["ai_data"] == {"input": "book a flight", "output": "booked UA 1", "model": "m-2",
                              "convo_id": "c9"}
    assert got["properties"]["steps"] == 3
    spans = {s["name"]: s for s in got["spans"]}
    assert set(spans) == {"search_flights", "pay", "lookup"}
    assert spans["search_flights"]["kind"] == "tool"
    assert spans["search_flights"]["input"] == '{"to": "SFO"}'
    assert spans["search_flights"]["output"] == '["UA 1", "AA 2"]'
    assert spans["search_flights"]["user_id"] == "user_1"
    # The process's OpenTelemetry resource: named by the first client made in it (sdk-tests when
    # this test runs first in its process), and carried by every span.
    from opentelemetry import trace
    named = trace.get_tracer_provider().resource.attributes["service.name"]
    assert spans["search_flights"]["resource"]["service.name"] == named
    assert spans["pay"]["status"] == "error" and "declined" in spans["pay"]["status_message"]
    assert spans["lookup"]["duration_ms"] == 250


def test_spans_from_other_instrumentation_join_the_event(server, client):
    from opentelemetry import trace

    tracer = trace.get_tracer("some-llm-instrumentation")
    turn = client.begin("user_1", "agent_run", input="hi")
    with tracer.start_as_current_span("openai.chat") as span:
        span.set_attribute("gen_ai.operation.name", "chat")
        span.set_attribute("gen_ai.request.model", "gpt-x")
    turn.finish(output="done")
    with tracer.start_as_current_span("after-the-turn"):
        pass
    client.flush()
    got = server.until(turn.event_id, lambda e: len(e["spans"]) >= 1)
    assert [(s["name"], s["kind"], s["model"]) for s in got["spans"]] == [
        ("openai.chat", "llm", "gpt-x")]


def test_interaction_as_a_context_manager_records_the_error(server, client):
    with pytest.raises(ValueError), client.begin("user_1", "agent_run", input="go") as turn:
        raise ValueError("boom")
    client.flush()
    got = server.until(turn.event_id, lambda e: e["status"] == "complete")
    assert got["status"] == "complete" and got["properties"]["error"] == "ValueError: boom"


def test_resume_in_another_client(server, client):
    turn = client.begin("user_1", "agent_run", input="start")
    client.flush()
    other = Client(server.write_key, endpoint=server.url, tracing=False)
    other.resume(turn.event_id).finish(output="finished elsewhere")
    assert other.shutdown()
    got = server.until(turn.event_id, lambda e: e["status"] == "complete")
    assert got["user_id"] == "user_1" and got["ai_data"] == {
        "input": "start", "output": "finished elsewhere"}


def test_indicators_and_identify(server, client):
    eid = client.track_ai("user_7", "chat_message", input="q", output="a")
    client.track_indicator(eid, "thumbs_down", indicator_type="feedback", sentiment="NEGATIVE",
                           comment="wrong")
    client.identify("user_7", {"plan": "team"})
    assert client.flush()
    got = server.until(eid, lambda e: e["indicators"])
    assert got["indicators"][0]["indicator_name"] == "thumbs_down"
    assert got["indicators"][0]["indicator_type"] == "feedback"
    assert got["indicators"][0]["properties"] == {"comment": "wrong"}
    deadline = time.monotonic() + 5
    # The user exists as soon as their event is stored; the traits come with the identify call.
    while time.monotonic() < deadline and not (server.user("user_7") or {}).get("traits"):
        time.sleep(0.05)
    assert server.user("user_7")["traits"] == {"plan": "team"}


def test_many_events_arrive_in_batches(server, client):
    ids = [client.track_ai("u", "chat", input=f"q{i}", output="a") for i in range(35)]
    assert client.flush()
    assert all(server.event(i) for i in (ids[0], ids[17], ids[34]))


# --- failure: the application must never be hurt ---

def test_bad_calls_do_not_raise_or_send(server, client, caplog):
    with caplog.at_level(logging.ERROR, logger="unfinished_machines"):
        assert client.track_ai("", "chat", input="x") is None
        assert client.track_ai("u", "chat") is None
        turn = client.begin("", "chat", input="x")
        turn.set_property("a", 1)
        with turn.tool("t") as call:
            call.set_output("o")
        turn.finish(output="y")
        client.track_indicator("", "x")
        client.identify("u", "not a dict")
    assert turn.event_id == ""
    assert client.flush()
    assert len(caplog.records) == 5


def test_no_key_means_nothing_is_sent(monkeypatch):
    monkeypatch.delenv("UM_WRITE_KEY", raising=False)
    c = Client(endpoint="http://127.0.0.1:1/v1")
    assert not c.enabled
    assert c.track_ai("u", "chat", input="x") is None
    c.begin("u", "chat", input="x").finish(output="y")
    assert c.flush() and c.shutdown()


def test_unreachable_server_reports_and_does_not_raise():
    c = Client("um_wk_x", endpoint="http://127.0.0.1:1/v1", tracing=False, upload_interval=60)
    started = time.monotonic()
    c.track_ai("u", "chat", input="x", output="y")
    result = c.flush(timeout=1.0)
    assert not result and result.pending == 1
    result = c.shutdown(timeout=0.5)
    assert not result and result.dropped == 1
    assert time.monotonic() - started < 6


def test_a_bad_key_is_reported_as_dropped(server, caplog):
    c = Client("um_wk_wrong", endpoint=server.url, tracing=False)
    c.track_ai("u", "chat", input="x", output="y")
    with caplog.at_level(logging.ERROR, logger="unfinished_machines"):
        result = c.flush()
    assert not result and result.dropped == 1
    assert "status 401" in caplog.text and "um_wk_wrong" not in caplog.text


def test_queue_full_drops_the_oldest(server):
    c = Client(server.write_key, endpoint=server.url, tracing=False, max_queue_size=3,
               upload_interval=60)
    for i in range(5):
        c.track_ai("u", "chat", input=f"q{i}", output="a", event_id=f"full-{i}-{id(c)}")
    result = c.flush()
    assert not result and result.dropped == 2
    assert server.event(f"full-4-{id(c)}") and server.event(f"full-1-{id(c)}", wait=0) is None
    c.shutdown()


def test_patches_for_one_event_merge_before_sending():
    a = {"event_id": "e", "timestamp": "t0", "ai_data": {"input": "i"}, "properties": {"n": {"x": 1}},
         "attachments": [{"type": "text", "value": "1"}], "is_pending": True}
    b = {"event_id": "e", "timestamp": "t1", "ai_data": {"output": "o"}, "properties": {"n": {"y": 2}},
         "attachments": [{"type": "text", "value": "2"}], "is_pending": False}
    merged = merge_patch(a, b)
    assert merged == {"event_id": "e", "timestamp": "t0", "ai_data": {"input": "i", "output": "o"},
                      "properties": {"n": {"x": 1, "y": 2}}, "is_pending": False,
                      "attachments": [{"type": "text", "value": "1"}, {"type": "text", "value": "2"}]}
    assert merge_patch(b, a)["is_pending"] is False


# --- process lifetime ---

def run_script(server, body, kill_after=None):
    script = textwrap.dedent(body)
    env = {**os.environ, **server.env()}
    proc = subprocess.Popen([sys.executable, "-c", script], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    if kill_after is None:
        out, err = proc.communicate(timeout=30)
        assert proc.returncode == 0, err
        return out.strip()
    line = proc.stdout.readline().strip()     # the script prints when it is ready to die
    time.sleep(kill_after)
    proc.send_signal(signal.SIGKILL)
    proc.wait(timeout=10)
    return line


def test_a_script_that_exits_without_flushing_still_delivers(server):
    eid = "exit-" + uuid.uuid4().hex
    run_script(server, f"""
        import unfinished_machines as um
        turn = um.begin("user_1", "agent_run", input="hello", event_id="{eid}")
        with turn.tool("search", input="q") as call:
            call.set_output("r")
        turn.finish(output="bye")
    """)
    got = server.until(eid, lambda e: e["status"] == "complete" and e["spans"])
    assert got["status"] == "complete" and got["ai_data"]["output"] == "bye"
    assert [s["name"] for s in got["spans"]] == ["search"]


def test_a_killed_run_leaves_its_input_and_finished_steps(server):
    """SIGKILL gives the SDK no chance to flush. What was sent before the kill
    must be on the server: the opening of the event and the spans that ended
    more than one sending interval (1 s) earlier."""
    eid = "kill-" + uuid.uuid4().hex
    run_script(server, f"""
        import time
        import unfinished_machines as um
        turn = um.begin("user_1", "agent_run", input="long task", event_id="{eid}")
        with turn.tool("step_one", input="a") as call:
            call.set_output("done")
        turn.set_property("progress", "step one done")
        print("ready", flush=True)
        with turn.tool("step_two", input="b"):
            time.sleep(60)
    """, kill_after=2.5)
    got = server.until(eid, lambda e: e["spans"] and "progress" in e["properties"])
    assert got is not None, "the event never reached the server"
    assert got["status"] == "pending"
    assert got["ai_data"] == {"input": "long task"}
    assert got["properties"]["progress"] == "step one done"
    assert [s["name"] for s in got["spans"]] == ["step_one"]   # step_two never ended


def test_the_sdk_connects_to_one_address_only(server):
    """A sandbox that allows one outbound address is enough: events, spans and
    the exit flush all go to the endpoint, and nothing else is looked up or dialled."""
    script = textwrap.dedent("""
        import json, socket
        dialled, looked_up = set(), set()
        real_connect, real_lookup = socket.socket.connect, socket.getaddrinfo
        def connect(self, address):
            dialled.add(f"{address[0]}:{address[1]}")
            return real_connect(self, address)
        def lookup(host, *args, **kwargs):
            looked_up.add(str(host))
            return real_lookup(host, *args, **kwargs)
        socket.socket.connect, socket.getaddrinfo = connect, lookup

        import unfinished_machines as um
        um.init(redact_pii=True)
        turn = um.begin("user_1", "agent_run", input="hello")
        with turn.tool("search", input="q") as call:
            call.set_output("r")
        turn.finish(output="bye")
        um.track_indicator(turn.event_id, "thumbs_up")
        um.identify("user_1", {"plan": "pro"})
        assert um.shutdown()
        print(json.dumps({"dialled": sorted(dialled), "looked_up": sorted(looked_up)}))
    """)
    done = subprocess.run([sys.executable, "-c", script], env={**os.environ, **server.env()},
                          capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    seen = json.loads(done.stdout.strip().splitlines()[-1])
    host, port = server.url.split("//")[1].split("/")[0].split(":")
    # The one address, by its number when the endpoint is a name (a container's, say).
    assert seen["dialled"] == [f"{socket.gethostbyname(host)}:{port}"]
    assert seen["looked_up"] == [host]
