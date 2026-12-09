"""The helper a customer's replay endpoint uses, against a stand-in for the server's
simulated-tools endpoint."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from unfinished_machines.simulation import SimulatedToolError, Simulation


@pytest.fixture
def tools():
    """Answers as the server does: lookup_order worked in production, refund failed, nothing else was called."""
    box = {"asked": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            box["asked"].append((self.headers.get("Authorization"), body))
            if self.headers.get("Authorization") != "Bearer um_sim_secret":
                status, out = 401, {"error": {"code": "unauthorized"}}
            elif body["name"] == "lookup_order":
                status, out = 200, {"matched": True, "exact": body["arguments"] == {"order_id": "A-1"},
                                    "output": "shipped", "error": None}
            elif body["name"] == "refund":
                status, out = 200, {"matched": True, "exact": True, "output": "", "error": "card declined"}
            else:
                status, out = 200, {"matched": False, "reason": "the production event did not call that tool"}
            data = json.dumps(out).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    box["base"] = f"http://127.0.0.1:{server.server_port}"
    yield box
    server.shutdown()


def request(tools, token="um_sim_secret", **more):
    return {"input": "Where is my order?", "event": "support_agent", **more,
            "simulation": {"run_id": "run-1", "replay_id": "replay-1", "production_event_id": "evt-1",
                           "tools_url": tools["base"] + "/v1/simulations/tools", "tools_token": token}}


def test_real_traffic_is_not_a_simulation():
    assert Simulation.from_request({"input": "hello"}) is None
    assert Simulation.from_request({"simulation": {"run_id": "r"}}) is None        # no input
    assert Simulation.from_request(["not", "an", "object"]) is None
    assert Simulation.from_request(None) is None


def test_a_replay_is_read_from_the_request(tools):
    sim = Simulation.from_request(request(tools, system_prompt="Be brief."))
    assert (sim.input, sim.event, sim.run_id, sim.replay_id, sim.production_event_id) == (
        "Where is my order?", "support_agent", "run-1", "replay-1", "evt-1")
    assert sim.system_prompt == "Be brief." and sim.pull_request is None and sim.can_simulate_tools
    assert "um_sim_secret" not in repr(sim)                                        # the token stays out of logs
    body = request(tools)
    body["simulation"]["pull_request"] = {"repo": "acme/agent", "number": 12, "head_sha": "abc"}
    assert Simulation.from_request(body).pull_request["head_sha"] == "abc"
    old = {"input": "hi", "simulation": {"run_id": "r", "replay_id": "p"}}         # a server without simulated tools
    assert Simulation.from_request(old).can_simulate_tools is False
    assert Simulation.from_request(old).tool("lookup_order").matched is False


def test_a_tool_result_comes_from_production(tools):
    sim = Simulation.from_request(request(tools), server=tools["base"])
    found = sim.tool("lookup_order", {"order_id": "A-1"})
    assert (found.matched, found.output, found.error, found.exact) == (True, "shipped", None, True)
    assert sim.tool("lookup_order", {"order_id": "B-2"}).exact is False
    assert tools["asked"][0] == ("Bearer um_sim_secret", {
        "replay_id": "replay-1", "name": "lookup_order", "arguments": {"order_id": "A-1"}})
    missing = sim.tool("search_web", {"q": "x"})
    assert missing.matched is False and "did not call" in missing.reason


def test_tool_or_uses_production_and_falls_back_to_the_real_tool(tools):
    sim = Simulation.from_request(request(tools))
    real = []
    assert sim.tool_or("lookup_order", {"order_id": "A-1"}, lambda: real.append("lookup")) == "shipped"
    assert sim.tool_or("search_web", {"q": "x"}, lambda: real.append("search") or "found") == "found"
    with pytest.raises(SimulatedToolError, match="card declined"):
        sim.tool_or("refund", {"order_id": "A-1"}, lambda: real.append("refund"))
    with pytest.raises(ZeroDivisionError):
        sim.tool_or("search_web", {"q": "y"}, lambda: 1 / 0)
    assert real == ["search"]                                                      # production's results were used
    assert sim.tool_calls == [
        {"name": "lookup_order", "simulated": True}, {"name": "search_web", "simulated": False},
        {"name": "refund", "simulated": True, "error": "card declined"},
        {"name": "search_web", "simulated": False, "error": "division by zero"}]


def test_a_bad_token_or_another_server_gives_no_simulated_tools(tools):
    refused = Simulation.from_request(request(tools, token="um_sim_wrong")).tool("lookup_order")
    assert refused.matched is False and "401" in refused.reason
    # The request names a server other than ours: nothing is sent there.
    elsewhere = Simulation.from_request(request(tools), server="https://um.example.com")
    assert elsewhere.can_simulate_tools is False and elsewhere.tools_token == ""
    before = len(tools["asked"])
    assert elsewhere.tool("lookup_order").matched is False and len(tools["asked"]) == before
    gone = Simulation.from_request({"input": "x", "simulation": {
        "replay_id": "p", "tools_url": "http://127.0.0.1:9/v1/simulations/tools", "tools_token": "t"}}, timeout=2)
    assert "could not be reached" in gone.tool("lookup_order").reason
