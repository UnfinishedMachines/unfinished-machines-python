"""Fixtures of the SDK tests. Tests that need a server use the `server` fixture: a server
already running (UM_TEST_SERVER), or one started for the run where its code is; without
either they are skipped."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
import random
import socket
import time
import uuid

import pytest
import requests


def free_port() -> int:
    """A port for a server about to be started. Below 32768, where the system hands out ports for
    connections and bind(0), so nothing takes it between this check and the server's own bind;
    and in a band of its own for each process of pytest -n, so they do not pick the same one."""
    worker = os.environ.get("PYTEST_XDIST_WORKER", "")
    band = int(worker[2:]) if worker[:2] == "gw" and worker[2:].isdigit() and int(worker[2:]) < 37 else None
    for _ in range(500):
        port = 10000 + band * 600 + random.randrange(600) if band is not None else random.randrange(10000, 32000)
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("no free port below 32768")


class Server:
    def __init__(self, services, port):
        self.services = services
        self.url = f"http://127.0.0.1:{port}/v1"
        self.slug = "sdk-" + uuid.uuid4().hex[:8]
        services.accounts.create_project(self.slug)
        self.write_key = services.accounts.create_key(self.slug, "write")
        self.read_key = services.accounts.create_key(self.slug, "read")

    @classmethod
    def running(cls, url, write_key, read_key):
        """A server that is already running, reached only over HTTP."""
        self = cls.__new__(cls)
        self.services, self.url, self.slug = None, url.rstrip("/"), ""
        self.write_key, self.read_key = write_key, read_key
        return self

    def user(self, user_id):
        r = requests.get(f"{self.url}/users/{user_id}",
                         headers={"Authorization": f"Bearer {self.read_key}"}, timeout=10)
        return r.json() if r.status_code == 200 else None

    def event(self, event_id, wait=5):
        r = requests.get(f"{self.url}/events/{event_id}", params={"wait": wait},
                         headers={"Authorization": f"Bearer {self.read_key}"}, timeout=wait + 5)
        return r.json() if r.status_code == 200 else None

    def until(self, event_id, check, seconds=20):
        """The event once `check(event)` holds; the last state seen otherwise."""
        deadline = time.monotonic() + seconds
        got = None
        while time.monotonic() < deadline:
            got = self.event(event_id, wait=1)
            if got is not None and check(got):
                return got
            time.sleep(0.1)
        return got

    def events(self, seconds=20, **params):
        """Matching events; an empty answer is asked again, since the worker
        applies a write a moment after it is accepted."""
        deadline = time.monotonic() + seconds
        while True:
            r = requests.get(f"{self.url}/events", params={"limit": 200, **params},
                             headers={"Authorization": f"Bearer {self.read_key}"}, timeout=10)
            found = r.json()["events"]
            if found or time.monotonic() > deadline:
                return found
            time.sleep(0.1)

    def send(self, path, body, attempts=20):
        """POST with the write key, sent again on 429 and 503 after the Retry-After the server
        gives, as the SDKs do: a server on a busy machine refuses a request it cannot store in
        time and stores nothing."""
        for _ in range(attempts):
            r = requests.post(f"{self.url}/{path}", json=body, timeout=10,
                              headers={"Authorization": f"Bearer {self.write_key}"})
            if r.status_code not in (429, 503):
                return r
            time.sleep(min(float(r.headers.get("Retry-After") or 1), 2))
        return r

    def env(self):
        return {"UM_WRITE_KEY": self.write_key, "UM_ENDPOINT": self.url}


@pytest.fixture(autouse=True)
def no_interaction_current():
    """Each test starts with no interaction current, whatever an earlier test began and left
    unfinished: a span started inside an interaction belongs to that interaction's client."""
    from unfinished_machines.interaction import current_interaction
    from unfinished_machines.tracing import current_identity, current_owner

    for var in (current_identity, current_interaction, current_owner):
        var.set(None)


@pytest.fixture(scope="session")
def server(tmp_path_factory):
    # UM_TEST_SERVER (a URL ending in /v1) with UM_TEST_WRITE_KEY and UM_TEST_READ_KEY: test
    # against a server that is already running. This is how the SDK is tested on Python
    # versions the server itself does not run on, and outside the repository the server is in.
    if os.environ.get("UM_TEST_SERVER"):
        yield Server.running(os.environ["UM_TEST_SERVER"], os.environ["UM_TEST_WRITE_KEY"],
                             os.environ["UM_TEST_READ_KEY"])
        return
    try:
        from local_server import start           # only where the server's code is
    except ImportError:
        pytest.skip("needs a server: set UM_TEST_SERVER (its address, ending in /v1), "
                    "UM_TEST_WRITE_KEY and UM_TEST_READ_KEY")
    yield from start(tmp_path_factory, Server)


@pytest.fixture
def client(server):
    from unfinished_machines import Client

    c = Client(server.write_key, endpoint=server.url, service_name="sdk-tests")
    yield c
    c.shutdown(timeout=5)


@pytest.fixture(scope="session")
def model_api():
    """A local stand-in for the OpenAI and Anthropic APIs."""
    def pick(names):
        """The tool to call: the docs' lookup_order when it is offered, else the first."""
        return "lookup_order" if "lookup_order" in names else names[0]

    def tool_result(body):
        return any(isinstance(m.get("content"), list) and any(
            isinstance(b, dict) and b.get("type") == "tool_result" for b in m["content"])
            for m in body.get("messages", []))

    sent = threading.Event()                 # a message has been sent to the stand-in session

    def session_events():
        """One turn of a Claude Managed Agents session, as its stream reports it."""
        def at(second):
            return f"2026-12-05T10:00:{second:02d}.000Z"
        usage = {"input_tokens": 12, "output_tokens": 5, "cache_read_input_tokens": 0,
                 "cache_creation_input_tokens": 0}
        return [
            {"type": "user.message", "id": "sevt_1", "processed_at": at(0),
             "content": [{"type": "text", "text": "Where is my order A-1001?"}]},
            {"type": "session.status_running", "id": "sevt_2", "processed_at": at(0)},
            {"type": "span.model_request_start", "id": "sevt_3", "processed_at": at(1)},
            {"type": "agent.tool_use", "id": "sevt_4", "processed_at": at(2), "name": "bash",
             "input": {"command": "grep A-1001 orders.csv"}, "evaluated_permission": "allow"},
            {"type": "span.model_request_end", "id": "sevt_5", "processed_at": at(2),
             "model_request_start_id": "sevt_3", "model_usage": usage, "is_error": False},
            {"type": "agent.tool_result", "id": "sevt_6", "processed_at": at(3), "tool_use_id": "sevt_4",
             "content": [{"type": "text", "text": "A-1001,shipped,Friday"}], "is_error": False},
            {"type": "span.model_request_start", "id": "sevt_7", "processed_at": at(4)},
            {"type": "span.model_request_end", "id": "sevt_8", "processed_at": at(5),
             "model_request_start_id": "sevt_7", "model_usage": usage, "is_error": False},
            {"type": "agent.message", "id": "sevt_9", "processed_at": at(5),
             "content": [{"type": "text", "text": "It arrives Friday."}]},
            {"type": "session.status_idle", "id": "sevt_10", "processed_at": at(5),
             "stop_reason": {"type": "end_turn"}},
        ]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            # The event stream of the stand-in session: it starts once a message is sent.
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if not sent.wait(10):
                return
            sent.clear()
            for event in session_events():
                self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())
                self.wfile.flush()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if "/v1/sessions" in self.path:
                if self.path.split("?")[0].endswith("/events"):
                    out = {"data": [{**e, "id": f"sevt_u{i}", "processed_at": None}
                                    for i, e in enumerate(body["events"])]}
                    sent.set()
                else:
                    out = {"id": "sesn_1", "type": "session", "status": "idle", "environment_id": "env_1",
                           "agent": {"id": body["agent"], "type": "agent", "name": "support", "version": 1,
                                     "model": {"id": "claude-opus-5-5"}, "tools": [], "skills": [],
                                     "mcp_servers": []},
                           "metadata": {}, "resources": [], "vault_ids": [],
                           "created_at": "2026-12-05T10:00:00Z", "updated_at": "2026-12-05T10:00:00Z"}
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.path = self.path.split("?")[0]              # Azure adds ?api-version=
            body.setdefault("model", self.path.split("/deployments/")[-1].split("/")[0])
            if self.path.endswith("/responses"):
                # The first request of a run with tools asks for the first tool;
                # the request that carries the tool's result gets the answer.
                items = body["input"] if isinstance(body["input"], list) else []
                if body.get("tools") and not any(i.get("type") == "function_call_output"
                                                 for i in items):
                    output = [{"type": "function_call", "id": "fc_1", "call_id": "call_1",
                               "status": "completed", "name": pick([t.get("name") for t in body["tools"]]),
                               "arguments": json.dumps({"order_id": "A-1001"})}]
                else:
                    # DSPy asks for its fields inside tags.
                    said = ("<answer>\nIt arrives Friday.\n</answer>"
                            if "<answer>" in json.dumps(body["input"]) else "It arrives Friday.")
                    output = [{"type": "message", "id": "msg_1", "status": "completed",
                               "role": "assistant", "content": [{
                                   "type": "output_text", "text": said,
                                   "annotations": []}]}]
                out = {"id": "resp_1", "object": "response", "created_at": 1,
                       "status": "completed", "model": body["model"], "output": output,
                       "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
                       "usage": {"input_tokens": 12, "output_tokens": 5, "total_tokens": 17,
                                 "input_tokens_details": {"cached_tokens": 0},
                                 "output_tokens_details": {"reasoning_tokens": 0}}}
            elif self.path.endswith("/converse"):
                # Amazon Bedrock's Converse API: a tool first when tools are offered.
                tools = [t["toolSpec"]["name"] for t in body.get("toolConfig", {}).get("tools", [])]
                answered = any("toolResult" in part for m in body["messages"] for part in m["content"])
                if tools and not answered:
                    content, stop = [{"toolUse": {"toolUseId": "call_1", "name": pick(tools),
                                                  "input": {"order_id": "A-1001"}}}], "tool_use"
                else:
                    content, stop = [{"text": "It arrives Friday."}], "end_turn"
                out = {"output": {"message": {"role": "assistant", "content": content}},
                       "stopReason": stop, "metrics": {"latencyMs": 1},
                       "usage": {"inputTokens": 12, "outputTokens": 5, "totalTokens": 17}}
            elif self.path.endswith(":generateContent"):
                # Google's API (Gemini and Vertex AI): a tool first when tools are offered.
                body["model"] = self.path.split("/models/")[-1].split(":")[0]
                tools = [d["name"] for t in body.get("tools", []) for d in t.get("functionDeclarations", [])]
                answered = any("functionResponse" in part for c in body["contents"] for part in c["parts"])
                if tools and not answered:
                    parts = [{"functionCall": {"name": pick(tools), "args": {"order_id": "A-1001"}}}]
                else:
                    parts = [{"text": "It arrives Friday."}]
                out = {"candidates": [{"content": {"role": "model", "parts": parts},
                                       "finishReason": "STOP", "index": 0}],
                       "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 5,
                                         "totalTokenCount": 17},
                       "modelVersion": body["model"]}
            elif self.path.endswith("/chat/completions"):
                # As with /responses: a request with tools and no tool result yet
                # gets a call of the first tool.
                if body.get("tools") and not any(m.get("role") == "tool"
                                                 for m in body["messages"]):
                    choice = {"index": 0, "finish_reason": "tool_calls", "message": {
                        "role": "assistant", "content": None, "tool_calls": [{
                            "id": "call_1", "type": "function", "function": {
                                "name": pick([t["function"]["name"] for t in body["tools"]]),
                                "arguments": json.dumps({"order_id": "A-1001"})}}]}}
                else:
                    choice = {"index": 0, "finish_reason": "stop", "message": {
                        "role": "assistant", "content": "It arrives Friday."}}
                # DSPy asks for its fields between markers.
                asked = json.dumps(body["messages"])
                if "[[ ## answer ## ]]" in asked:
                    choice["message"]["content"] = (
                        "[[ ## answer ## ]]\nIt arrives Friday.\n\n[[ ## completed ## ]]")
                elif "<answer>" in asked:
                    choice["message"]["content"] = "<answer>\nIt arrives Friday.\n</answer>"
                if body.get("stream"):
                    self.stream_chat(body, choice["message"], choice["finish_reason"])
                    return
                out = {"id": "chatcmpl-1", "object": "chat.completion", "created": 1,
                       "model": body["model"], "choices": [choice],
                       "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}}
            elif self.path.endswith("/messages") and (body.get("tools") or tool_result(body)):
                # Claude's Messages API with tools: the first tool, then the answer. The tool
                # runner's request with the result continues a thread and names no tools.
                answered = tool_result(body)
                content, stop = ([{"type": "text", "text": "It arrives Friday."}], "end_turn") if answered else (
                    [{"type": "tool_use", "id": "toolu_1", "name": pick([t["name"] for t in body["tools"]]),
                      "input": {"order_id": "A-1001"}}], "tool_use")
                out = {"id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
                       "content": content, "stop_reason": stop, "stop_sequence": None,
                       "usage": {"input_tokens": 12, "output_tokens": 5}}
            else:
                out = {"id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
                       "content": [{"type": "text", "text": "Sent to ada@example.com."}],
                       "stop_reason": "end_turn", "stop_sequence": None,
                       "usage": {"input_tokens": 20, "output_tokens": 7}}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def stream_chat(self, body, message, finish):
            """The same answer as server-sent events, for clients that stream."""
            def chunk(delta, finish_reason=None, **more):
                return {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1,
                        "model": body["model"], "choices": [
                            {"index": 0, "delta": delta, "finish_reason": finish_reason}], **more}
            chunks = [chunk({"role": "assistant", "content": ""})]
            for i, call in enumerate(message.get("tool_calls") or []):
                chunks.append(chunk({"tool_calls": [{"index": i, **call}]}))
            if message.get("content"):
                chunks.append(chunk({"content": message["content"]}))
            chunks.append(chunk({}, finish))
            usage = {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}
            if (body.get("stream_options") or {}).get("include_usage"):
                chunks.append({**chunk({}), "choices": [], "usage": usage})
            data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data.encode())))
            self.end_headers()
            self.wfile.write(data.encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)      # a session's stream stays open while events are sent
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture(autouse=True)
def no_turn_left_open():
    """A test that begins a turn and never finishes it must not leave it current for the next."""
    from unfinished_machines.interaction import current_interaction
    from unfinished_machines.tracing import current_identity
    marks = current_interaction.set(None), current_identity.set(current_identity.get())
    yield
    current_interaction.reset(marks[0])
    current_identity.reset(marks[1])

