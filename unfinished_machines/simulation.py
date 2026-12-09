"""Simulations: tell a replay from real traffic, and use production's tool results.

A simulation run posts production inputs to the endpoint you gave it. In that endpoint:

    from unfinished_machines.simulation import Simulation

    def replay(body: dict) -> dict:                 # the JSON body of the POST
        sim = Simulation.from_request(body, server="https://um.example.com")
        if sim is None:
            ...                                     # not a simulation
        answer = my_agent(sim.input, system_prompt=sim.system_prompt, tools=tools_for(sim))
        return {"output": answer.text, "tool_calls": sim.tool_calls}

    def lookup_order(sim, order_id):
        # What production got back for this call, or the real tool when production never made it.
        return sim.tool_or("lookup_order", {"order_id": order_id}, lambda: real_lookup(order_id))

Only the standard library is used, and nothing here needs `um.init()`.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .addresses import allowed_url

__all__ = ["Simulation", "SimulatedToolError", "ToolResult"]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is an error: the tools token goes to the address the server gave, or nowhere."""

    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


class SimulatedToolError(Exception):
    """The tool failed in production, so it fails in the replay: the message is production's."""


@dataclass
class ToolResult:
    matched: bool                    # production called this tool; `output` is what it returned
    output: str = ""
    error: str | None = None         # set when the call failed in production
    exact: bool = False              # the arguments were the same as production's
    reason: str = ""                 # when not matched: why


@dataclass
class Simulation:
    """One replay, as read from the request a simulation run sent."""

    input: str
    run_id: str = ""
    replay_id: str = ""
    production_event_id: str = ""
    event: str = ""
    system_prompt: str | None = None            # a prompt to try, from the playground
    pull_request: dict[str, Any] | None = None  # {repo, number, head_sha, ...} for a pull request run
    tools_url: str = ""
    tools_token: str = field(default="", repr=False)
    timeout: float = 10.0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)   # for the answer's "tool_calls"

    @classmethod
    def from_request(cls, body: Any, server: str | None = None, timeout: float = 10.0) -> Simulation | None:
        """The replay a request body describes, or None when the body is not a simulation's.

        `server` is the address of your Unfinished Machines server. Give it, and simulated
        tools are asked for only there: a request that names another address gets no
        simulated tools. Check the request's bearer token yourself before trusting any of it.
        """
        marker = body.get("simulation") if isinstance(body, dict) else None
        if not isinstance(marker, dict) or not isinstance(body.get("input"), str):
            return None
        url, token = str(marker.get("tools_url") or ""), str(marker.get("tools_token") or "")
        if server is not None and not url.startswith(server.rstrip("/") + "/"):
            url, token = "", ""
        if not allowed_url(url, None):
            # https, or http to a local host (UM_ALLOW_HTTP=1 allows any): the token must not
            # cross the network in the clear.
            url, token = "", ""
        prompt, pull = body.get("system_prompt"), marker.get("pull_request")
        return cls(input=body["input"], run_id=str(marker.get("run_id") or ""),
                   replay_id=str(marker.get("replay_id") or ""),
                   production_event_id=str(marker.get("production_event_id") or ""),
                   event=str(body.get("event") or ""),
                   system_prompt=prompt if isinstance(prompt, str) and prompt.strip() else None,
                   pull_request=pull if isinstance(pull, dict) else None,
                   tools_url=url, tools_token=token, timeout=timeout)

    @property
    def can_simulate_tools(self) -> bool:
        return bool(self.tools_url and self.tools_token and self.replay_id)

    def tool(self, name: str, arguments: Any = None) -> ToolResult:
        """What production got back from the tool `name` for the closest arguments.

        Never raises for a missing or unreachable result: `matched` is False and `reason`
        says why. The request is recorded on the run either way.
        """
        if not self.can_simulate_tools:
            return ToolResult(False, reason="this request carries no simulated tools")
        request = urllib.request.Request(
            self.tools_url, method="POST",
            data=json.dumps({"replay_id": self.replay_id, "name": name, "arguments": arguments},
                            default=str).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.tools_token}",
                     "User-Agent": "unfinished-machines-python-simulation/1"})
        try:
            with _OPENER.open(request, timeout=self.timeout) as response:
                data = json.loads(response.read(2_000_000))
        except urllib.error.HTTPError as exc:
            if 300 <= exc.code < 400:
                return ToolResult(False, reason=f"the server answered with a redirect (status "
                                                f"{exc.code}); redirects are not followed")
            return ToolResult(False, reason=f"the server answered with status {exc.code}")
        except Exception as exc:  # noqa: BLE001
            return ToolResult(False, reason=f"the server could not be reached ({type(exc).__name__})")
        if not isinstance(data, dict) or not data.get("matched"):
            reason = data.get("reason") if isinstance(data, dict) else None
            return ToolResult(False, reason=str(reason or "production did not call this tool"))
        error = data.get("error")
        return ToolResult(True, output=str(data.get("output") or ""),
                          error=str(error) if error else None, exact=bool(data.get("exact")))

    def tool_or(self, name: str, arguments: Any, call: Callable[[], Any]) -> Any:
        """Production's result for the tool if there is one, else the result of `call()`.

        A call that failed in production raises SimulatedToolError. Each use is added to
        `tool_calls`, ready to return as the answer's "tool_calls".
        """
        found = self.tool(name, arguments)
        if found.matched:
            self.tool_calls.append({"name": name, "simulated": True, **({"error": found.error} if found.error else {})})
            if found.error:
                raise SimulatedToolError(found.error)
            return found.output
        try:
            result = call()
        except Exception as exc:
            self.tool_calls.append({"name": name, "simulated": False, "error": str(exc)[:500] or type(exc).__name__})
            raise
        self.tool_calls.append({"name": name, "simulated": False})
        return result
