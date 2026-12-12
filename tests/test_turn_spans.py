"""A model call belongs to the turn it is made in, and to nothing else.

The server makes an event of every trace whose spans name no event. So a model call that
the SDK sent from outside any turn became an event of its own, named after the span
(`anthropic.messages.create`), with a request ID for a user and no input or output. These
tests hold the rules that stop that:

- a call made between `begin` and `finish` is a span of that turn's event, with its tokens;
- a call made outside any turn is not sent once the application sends events itself;
- an application that sends no events still has its calls sent, a moment later;
- `instrument=False` records no model call, whatever made the span;
- a turn begun with a `timestamp` has its spans at that time.

No model is called. The model client is a stand-in that makes the span the Anthropic client
makes for a request: its scope, its name, the model and the token counts, and no content.
"""

from __future__ import annotations

import threading
import time
import uuid
from datetime import datetime, timedelta, timezone

import pytest
import requests
from opentelemetry import trace
from opentelemetry.trace import SpanKind
from test_delivery import StandIn

from unfinished_machines import Client, tracing

ANTHROPIC = "com.anthropic.sdk.python"          # the scope of the spans the Anthropic client makes
OPENLLMETRY = "opentelemetry.instrumentation.anthropic"
EVENT_ID = tracing.ASSOC + "event_id"


def model_call(model="claude-test", tokens=(1200, 300), scope=ANTHROPIC, request="req_test"):
    """What a model client that traces itself does around one request."""
    tracer = trace.get_tracer(scope)
    with tracer.start_as_current_span("anthropic.messages.create", kind=SpanKind.CLIENT, attributes={
            "gen_ai.provider.name": "anthropic", "gen_ai.operation.name": "chat",
            "gen_ai.request.model": model}) as span:
        span.set_attribute("gen_ai.response.model", model)
        span.set_attribute("gen_ai.usage.input_tokens", tokens[0])
        span.set_attribute("gen_ai.usage.output_tokens", tokens[1])
        span.set_attribute("anthropic.request.id", request)


@pytest.fixture
def standin():
    s = StandIn()
    yield s
    s.close()


@pytest.fixture(autouse=True)
def no_extras(monkeypatch):
    """The SDK as `pip install unfinished-machines` gives it: none of OpenLLMetry's packages to
    turn on, so the only span of a model call is the one its client makes."""
    monkeypatch.setattr(tracing, "INSTRUMENTORS", {})


def make(standin, **options):
    return Client("um_wk_test", endpoint=standin.url, handle_sigterm=False, **options)


def spans(standin):
    """Every span sent, flat, with its attributes as a dict."""
    out = []
    for path, items, _headers in standin.requests:
        if not path.endswith("/traces"):
            continue
        for body in items:
            for resource in body["resourceSpans"]:
                for scope in resource["scopeSpans"]:
                    for span in scope["spans"]:
                        attributes = {a["key"]: next(iter(a["value"].values())) for a in span["attributes"]}
                        out.append({**span, "scope": scope["scope"]["name"], "attributes": attributes})
    return out


def events(standin):
    """The IDs of the events sent, whole or as patches."""
    return {item["event_id"] for path, items, _h in standin.requests
            if "/events/" in path for item in items}


# --- with the defaults ---

def test_a_model_call_in_a_turn_is_a_span_of_its_event_and_one_outside_is_not_sent(standin):
    c = make(standin)                                   # the defaults: tracing and instrument on
    model_call(request="req_before")                    # before the first turn: not the agent's
    turn = c.begin("user_1", "support_agent", input="Where is my order?")
    model_call(tokens=(1200, 300))
    turn.finish(output="It arrives Friday.")
    model_call(request="req_after")                     # after it: not the agent's either
    assert c.shutdown()

    assert events(standin) == {turn.event_id}
    sent = spans(standin)
    assert len(sent) == 1                               # the two outside are not sent at all
    call = sent[0]
    assert call["attributes"][EVENT_ID] == turn.event_id
    assert call["attributes"][tracing.ASSOC + "user_id"] == "user_1"
    assert call["attributes"]["gen_ai.response.model"] == "claude-test"
    assert (call["attributes"]["gen_ai.usage.input_tokens"],
            call["attributes"]["gen_ai.usage.output_tokens"]) == ("1200", "300")


def test_a_call_outside_any_turn_is_not_sent_once_track_ai_is_used(standin):
    c = make(standin)
    model_call(request="req_1")                         # the turn's own call, made before it is reported
    event_id = c.track_ai("user_1", "support_agent", input="hi", output="hello", model="claude-test")
    model_call(request="req_2")
    assert c.shutdown()
    assert events(standin) == {event_id} and spans(standin) == []


def test_a_call_in_another_thread_outside_any_turn_is_not_sent(standin):
    c = make(standin)
    turn = c.begin("user_1", "support_agent", input="hi")
    worker = threading.Thread(target=model_call)        # the turn does not cross into a new thread
    worker.start()
    worker.join()
    with turn.task("answer"):
        inside = threading.Thread(target=model_call)
        inside.start()
        inside.join()
        model_call()                                    # this thread: inside the task
    turn.finish(output="hello")
    assert c.shutdown()
    sent = spans(standin)
    assert sorted(s["name"] for s in sent) == ["answer.task", "anthropic.messages.create"]
    task = next(s for s in sent if s["name"] == "answer.task")
    assert next(s for s in sent if s is not task)["parentSpanId"] == task["spanId"]


def test_a_sampled_out_turn_takes_its_model_calls_with_it(standin):
    c = make(standin, sample_rate=0.0)
    turn = c.begin("user_1", "support_agent", input="hi")
    model_call()
    turn.finish(output="hello")
    assert c.shutdown()
    assert standin.requests == []


def test_a_clients_tool_runner_outside_any_turn_goes_with_its_calls(standin):
    c = make(standin)
    c.track_ai("user_1", "support_agent", input="hi", output="hello")
    tracer = trace.get_tracer(ANTHROPIC)
    with tracer.start_as_current_span("anthropic.messages.tool_runner"):
        model_call()
        with trace.get_tracer("my.app").start_as_current_span("lookup_order"):
            pass
    assert c.shutdown()
    assert spans(standin) == []


def test_other_spans_outside_a_turn_are_still_sent(standin):
    """A framework's or the application's own trace outside a turn is an event made from the
    trace, as the docs say: only a model client's own trace is left out."""
    c = make(standin)
    c.track_ai("user_1", "support_agent", input="hi", output="hello")
    with trace.get_tracer("my.app").start_as_current_span("nightly_report"):
        model_call()                                    # inside the application's span: part of its trace
    assert c.shutdown()
    assert sorted(s["name"] for s in spans(standin)) == ["anthropic.messages.create", "nightly_report"]


# --- an application that sends no events of its own ---

def test_an_application_that_sends_no_events_still_has_its_model_calls_sent(standin, monkeypatch):
    monkeypatch.setattr(tracing, "HOLD_SECONDS", 0.3)
    c = make(standin, upload_interval=0.05)
    model_call(request="req_1")
    assert c._tracing._outgoing.mode == tracing.UNDECIDED and spans(standin) == []     # held
    deadline = time.monotonic() + 10
    while not spans(standin) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert [s["attributes"]["anthropic.request.id"] for s in spans(standin)] == ["req_1"]
    assert c._tracing._outgoing.mode == tracing.TRACES
    model_call(request="req_2")                         # no longer held
    assert c.flush()
    assert [s["attributes"]["anthropic.request.id"] for s in spans(standin)] == ["req_1", "req_2"]
    # It starts to send events: from here on a call outside a turn is not one.
    c.track_ai("user_1", "support_agent", input="hi", output="hello")
    model_call(request="req_3")
    assert c.shutdown()
    assert len(spans(standin)) == 2


def test_a_flush_sends_the_calls_that_are_held(standin):
    c = make(standin)
    model_call(request="req_1")
    assert spans(standin) == []
    assert c.flush()                                    # a script that ends: nothing is left behind
    assert [s["attributes"]["anthropic.request.id"] for s in spans(standin)] == ["req_1"]
    # A flush decides nothing: the next call waits again, and a turn still lets it go.
    model_call(request="req_2")
    c.begin("user_1", "support_agent", input="hi").finish(output="hello")
    assert c.shutdown()
    assert len(spans(standin)) == 1


def test_many_held_calls_are_sent_without_waiting(standin, monkeypatch):
    monkeypatch.setattr(tracing, "MAX_HELD", 3)
    c = make(standin)
    for n in range(5):
        model_call(request=f"req_{n}")
    assert c._tracing._outgoing.mode == tracing.TRACES
    assert c.shutdown()
    assert len(spans(standin)) == 5


# --- instrument=False ---

@pytest.mark.parametrize("instrument", [False, ["openai"]])
def test_instrument_off_records_no_model_call_whatever_made_its_span(standin, instrument):
    c = make(standin, instrument=instrument)
    turn = c.begin("user_1", "support_agent", input="hi")
    model_call()                                        # a client that makes its own spans
    model_call(scope=ANTHROPIC + ".bedrock")            # the same client for another platform
    model_call(scope=OPENLLMETRY)                       # instrumentation another client of the process turned on
    with turn.tool("lookup_order", input="A-1001") as call:
        call.set_output("shipped")
    turn.finish(output="hello")
    model_call()                                        # and outside a turn
    assert c.shutdown()
    assert [s["name"] for s in spans(standin)] == ["lookup_order.tool"]


def test_instrument_as_a_list_records_the_clients_it_names(standin):
    c = make(standin, instrument=["anthropic"])
    turn = c.begin("user_1", "support_agent", input="hi")
    model_call()
    model_call(scope="opentelemetry.instrumentation.openai.v1")
    model_call(scope="opentelemetry.instrumentation.openai_agents")     # a framework, not a model client
    turn.finish(output="hello")
    assert c.shutdown()
    assert sorted(s["scope"] for s in spans(standin)) == [
        ANTHROPIC, "opentelemetry.instrumentation.openai_agents"]


# --- a turn recorded after the fact ---

def test_a_turn_begun_with_a_timestamp_has_its_spans_at_that_time(standin):
    c = make(standin)
    then = datetime.now(timezone.utc) - timedelta(days=13, hours=5)
    stamp = then.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    with c.begin("user_1", "support_agent", input="Where is my order?", timestamp=stamp) as turn:
        model_call()
        with turn.tool("lookup_order", input="A-1001") as call:
            call.set_output("shipped")
        turn.track_tool("send_email", input="x", output="sent", duration_ms=250)
        turn.track_model_call("claude-test", input="hi", output="It arrives Friday.",
                              input_tokens=900, output_tokens=40, duration_ms=1500)
        worker = threading.Thread(target=lambda: turn.track_tool("from_a_thread", duration_ms=10))
        worker.start()
        worker.join()
        turn.finish(output="It arrives Friday.")
    after = c.begin("user_1", "support_agent", input="And now?")       # not backdated
    model_call(request="req_now")
    after.finish(output="Now.")
    assert c.shutdown()

    opened = next(item for path, items, _h in standin.requests if path.endswith("track_partial")
                  for item in items if item["event_id"] == turn.event_id and "timestamp" in item)
    assert opened["timestamp"] == stamp
    sent = spans(standin)
    old = [s for s in sent if s["attributes"][EVENT_ID] == turn.event_id]
    assert sorted(s["name"] for s in old) == [
        "anthropic.messages.create", "chat claude-test", "from_a_thread.tool", "lookup_order.tool",
        "send_email.tool"]
    start = then.timestamp() * 1e9
    for span in old:
        # Each is as long after the turn's time as it was made after `begin`: within a minute here.
        assert -2e9 < int(span["startTimeUnixNano"]) - start < 60e9, span["name"]
        assert int(span["endTimeUnixNano"]) >= int(span["startTimeUnixNano"])
    recorded = next(s for s in old if s["name"] == "chat claude-test")
    assert int(recorded["endTimeUnixNano"]) - int(recorded["startTimeUnixNano"]) == 1_500_000_000
    assert recorded["attributes"]["traceloop.span.kind"] == "llm"
    assert (recorded["attributes"]["gen_ai.usage.input_tokens"],
            recorded["attributes"]["gen_ai.usage.output_tokens"]) == ("900", "40")
    now = next(s for s in sent if s["attributes"][EVENT_ID] == after.event_id)
    assert abs(int(now["startTimeUnixNano"]) - time.time_ns()) < 60e9


def test_a_timestamp_that_is_not_a_time_moves_nothing(standin):
    c = make(standin)
    turn = c.begin("user_1", "support_agent", input="hi", timestamp="last Tuesday")
    model_call()
    turn.finish(output="hello")
    assert c.shutdown()
    assert abs(int(spans(standin)[0]["startTimeUnixNano"]) - time.time_ns()) < 60e9


# --- against the server: the event's page and Usage ---

def usage(server, **params):
    r = requests.get(f"{server.url}/usage", params=params,
                     headers={"Authorization": f"Bearer {server.read_key}"}, timeout=10)
    assert r.status_code == 200, r.text
    return r.json()


def test_usage_shows_the_cost_of_a_turn_on_the_day_the_turn_is_dated(server):
    # A day of its own, long ago: the server's project is shared with the other tests.
    day = (datetime.now(timezone.utc) - timedelta(days=400 + uuid.uuid4().int % 3000)).replace(
        hour=10, minute=0, second=0, microsecond=0)
    window = {"start": day.replace(hour=0).isoformat(), "end": (day.replace(hour=0) + timedelta(days=1)).isoformat()}
    user = "user_" + uuid.uuid4().hex[:8]
    c = Client(server.write_key, endpoint=server.url, handle_sigterm=False)
    model_call(model="claude-fable-5-2", request="req_customer_" + user)       # a simulated customer: not the agent's
    turn = c.begin(user, "support_agent", input="Where is my order?",
                   timestamp=day.isoformat().replace("+00:00", "Z"))
    model_call(model="claude-fable-5-2", tokens=(1200, 300))
    model_call(model="claude-fable-5-2", tokens=(1800, 100))
    turn.finish(output="It arrives Friday.")
    assert c.shutdown()

    got = server.until(turn.event_id, lambda e: len(e["spans"]) == 2 and e["status"] == "complete"
                       and e["ai_data"].get("model"))
    assert [s["kind"] for s in got["spans"]] == ["llm", "llm"]
    assert sorted(s["input_tokens"] for s in got["spans"]) == [1200, 1800]
    assert got["ai_data"]["model"] == "claude-fable-5-2"        # from its model calls
    assert got["timestamp"].startswith(day.strftime("%Y-%m-%dT10:00:00"))
    assert all(s["start_time"].startswith(day.strftime("%Y-%m-%d")) for s in got["spans"])

    seen = usage(server, **window)
    assert [(m["model"], m["calls"], m["input_tokens"], m["output_tokens"]) for m in seen["models"]] == [
        ("claude-fable-5-2", 2, 3000, 400)]
    # 3,000 tokens in at $8 a million and 400 out at $40 a million.
    assert seen["total_cost"] == pytest.approx(0.04)
    assert [d["day"] for d in seen["days"]] == [day.strftime("%Y-%m-%d")]
    assert (seen["events"], seen["events_without_tokens"]) == (1, 0)
    assert [e["event_id"] for e in server.events(user_id=user)] == [turn.event_id]
