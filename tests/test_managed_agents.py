"""Claude Managed Agents sessions, recorded from the events the app sends and reads.

The real `anthropic` client talks to a local stand-in for the Sessions API, written from
Anthropic's reference: a session, an events endpoint, and a server-sent event stream.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from unfinished_machines import Client
from unfinished_machines.managed_agents import wrap

T = "2026-12-05T10:00:{:02d}.{:03d}Z"


def turn_script(custom):
    """The events of one turn, in order. `None` is where the stream waits for the app's tool result."""
    n = iter(range(1, 100))
    def ev(kind, second, **fields):
        return {"type": kind, "id": f"sevt_{next(n)}", "processed_at": T.format(second, 250), **fields}
    usage = {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 30, "cache_creation_input_tokens": 10}
    script = [
        ev("session.status_running", 0),
        ev("span.model_request_start", 1),
        ev("agent.message", 2, content=[{"type": "text", "text": "Let me check."}]),
        ev("agent.tool_use", 2, name="bash", input={"command": "ls"}, evaluated_permission="allow"),
        ev("span.model_request_end", 2, model_request_start_id="sevt_2", model_usage=usage, is_error=False),
        ev("agent.tool_result", 4, tool_use_id="sevt_4", content=[{"type": "text", "text": "orders.csv"}], is_error=False),
        ev("agent.mcp_tool_use", 5, name="search", mcp_server_name="docs", input={"q": "A-1001"}),
        ev("agent.mcp_tool_result", 6, mcp_tool_use_id="sevt_7", content=[{"type": "text", "text": "timeout"}], is_error=True),
    ]
    if custom:
        script += [ev("agent.custom_tool_use", 7, name="lookup_order", input={"order_id": "A-1001"}),
                   ev("session.status_idle", 7, stop_reason={"type": "requires_action", "event_ids": ["sevt_9"]}),
                   None]
    script += [
        ev("span.model_request_start", 8),
        ev("span.model_request_end", 9, model_request_start_id=f"sevt_{11 if custom else 9}", model_usage=usage, is_error=False),
        ev("agent.message", 9, content=[{"type": "text", "text": "It arrives Friday."}]),
        ev("session.status_idle", 10, stop_reason={"type": "end_turn"}),
    ]
    return script


@pytest.fixture
def sessions_api():
    state = {"custom": False, "sent": threading.Event(), "result": threading.Event(), "bodies": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["bodies"].append((self.path.split("?")[0], body))
            if self.path.split("?")[0] == "/v1/sessions":
                self.reply({"id": "sesn_1", "type": "session", "status": "idle", "environment_id": "env_1",
                            "agent": {"id": "agent_1", "type": "agent", "name": "support", "version": 1,
                                      "model": {"id": "claude-opus-5-5"}, "tools": [], "skills": [],
                                      "mcp_servers": []},
                            "metadata": {}, "resources": [], "vault_ids": [],
                            "created_at": T.format(0, 0), "updated_at": T.format(0, 0)})
                return
            kinds = [e["type"] for e in body["events"]]
            self.reply({"data": [{**e, "id": f"sevt_u{i}", "processed_at": None} for i, e in enumerate(body["events"])]})
            if "user.message" in kinds:
                state["sent"].set()
            if "user.custom_tool_result" in kinds:
                state["result"].set()

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def emit(event):
                self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())
                self.wfile.flush()

            assert state["sent"].wait(10)
            emit({"type": "user.message", "id": "sevt_u0", "processed_at": T.format(0, 0),
                  "content": [{"type": "text", "text": "Where is my order A-1001?"}]})
            for event in turn_script(state["custom"]):
                if event is None:
                    assert state["result"].wait(10)
                    emit({"type": "user.custom_tool_result", "id": "sevt_u1", "processed_at": T.format(7, 500),
                          "custom_tool_use_id": "sevt_9", "content": [{"type": "text", "text": "shipped, arrives Friday"}]})
                else:
                    emit(event)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{server.server_port}"
    yield state
    server.shutdown()


def run_turn(claude, custom):
    """The loop Anthropic documents: open the stream, send, read until the agent is done."""
    session = claude.beta.sessions.create(agent="agent_1", environment_id="env_1")
    said = []
    with claude.beta.sessions.events.stream(session.id) as stream:
        claude.beta.sessions.events.send(session.id, events=[
            {"type": "user.message", "content": [{"type": "text", "text": "Where is my order A-1001?"}]}])
        for event in stream:
            if event.type == "agent.message":
                said.append(event.content[0].text)
            elif event.type == "agent.custom_tool_use":
                claude.beta.sessions.events.send(session.id, events=[
                    {"type": "user.custom_tool_result", "custom_tool_use_id": event.id,
                     "content": [{"type": "text", "text": "shipped, arrives Friday"}]}])
            elif event.type == "session.status_idle" and event.stop_reason.type != "requires_action":
                break
    return session, said


def recorded(server, user):
    found = server.events(user_id=user)
    assert len(found) == 1
    return found[0], server.until(found[0]["event_id"], lambda e: e["status"] == "complete" and len(e["spans"]) >= 4)


@pytest.mark.parametrize("custom", [False, True])
def test_a_turn_is_one_event_with_its_model_requests_and_tools(server, sessions_api, custom):
    import anthropic

    sessions_api["custom"] = custom
    user = f"user_managed_{int(custom)}"
    um = Client(server.write_key, endpoint=server.url)
    claude = anthropic.Anthropic(api_key="test", base_url=sessions_api["url"], open_telemetry=False)
    wrap(claude, user_id=user, um_client=um, properties={"plan": "pro"})

    session, said = run_turn(claude, custom)
    assert said == ["Let me check.", "It arrives Friday."]              # the app sees what it always saw
    assert um.shutdown()

    _listed, got = recorded(server, user)
    assert got["event"] == "managed_agent_session"
    assert got["ai_data"] == {"input": "Where is my order A-1001?", "output": "It arrives Friday.",
                              "model": "claude-opus-5-5", "convo_id": session.id}
    assert got["properties"]["plan"] == "pro" and got["properties"]["stop_reason"] == "end_turn"
    assert got["properties"]["anthropic.session.id"] == "sesn_1"

    spans = sorted(got["spans"], key=lambda s: s["start_time"])
    expected = [("model_request", "llm"), ("bash", "tool"), ("docs.search", "tool")]
    expected += [("lookup_order", "tool")] if custom else []
    expected += [("model_request", "llm")]
    assert [(s["name"], s["kind"]) for s in spans] == expected
    by = {s["name"]: s for s in spans}
    assert (by["bash"]["input"], by["bash"]["output"], by["bash"]["status"]) == ('{"command": "ls"}', "orders.csv", "unset")
    assert by["bash"]["duration_ms"] == 2000                            # from the events' own times
    assert (by["docs.search"]["status"], by["docs.search"]["status_message"]) == ("error", "timeout")
    if custom:
        assert json.loads(by["lookup_order"]["input"]) == {"order_id": "A-1001"}
        assert by["lookup_order"]["output"] == "shipped, arrives Friday"
    call = spans[0]
    assert (call["model"], call["input_tokens"], call["output_tokens"]) == ("claude-opus-5-5", 140, 20)
    assert call["duration_ms"] == 1000
    summary = server.events(user_id=user)[0]["summary"]                 # read again, now the spans are in
    assert (summary["input_tokens"], summary["output_tokens"]) == (280, 40)


def test_a_turn_the_app_stops_watching_is_closed_as_it_is(server, sessions_api):
    import anthropic

    um = Client(server.write_key, endpoint=server.url)
    claude = anthropic.Anthropic(api_key="test", base_url=sessions_api["url"], open_telemetry=False)
    recorder = wrap(claude, user_id="user_managed_left", um_client=um)
    session = claude.beta.sessions.create(agent="agent_1", environment_id="env_1")
    with claude.beta.sessions.events.stream(session.id) as stream:
        claude.beta.sessions.events.send(session.id, events=[
            {"type": "user.message", "content": [{"type": "text", "text": "Where is my order A-1001?"}]}])
        for event in stream:
            if event.type == "agent.tool_use":
                break                                                   # the app walks away mid-turn
    recorder.close()
    assert um.shutdown()
    found = server.events(user_id="user_managed_left")
    got = server.until(found[0]["event_id"], lambda e: e["status"] == "complete" and len(e["spans"]) >= 1)
    assert got["properties"]["stop_reason"] == "not_finished"
    assert got["ai_data"]["output"] == "Let me check."
    tool = next(s for s in got["spans"] if s["kind"] == "tool")
    assert (tool["name"], tool["status"], tool["status_message"]) == ("bash", "error", "no result arrived")
