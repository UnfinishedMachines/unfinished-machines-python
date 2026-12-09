"""Run a simulation where your code is: `python -m unfinished_machines simulate`.

A simulation replays production events against a changed agent. The server can post them
to an address where a copy of the agent runs; this command is for when there is no such
address, or it does not run the code you want to test. It runs in your CI, on the pull
request's checkout:

    python -m unfinished_machines simulate --agent support --entry my_agent.replay:replay \\
        --pull-request acme/agent#12 --sha "$HEAD_SHA" --fail-on-findings

`--entry` names a function, `module:function`, with the contract of a replay endpoint: it
takes the request (`{"input", "event", "simulation": {...}}`; read it with
`Simulation.from_request`) and returns `{"output": "...", "tool_calls": [...]}`, or just
the answer as text. The command asks the server for the agent's newest production events,
calls the function for each, sends back what it did, and prints the server's review.

It reads a **read key** from UM_READ_KEY and the server from UM_ENDPOINT. In GitHub Actions
on a pull request it names that pull request by itself (from GITHUB_REPOSITORY, GITHUB_REF
and the event file), so `--pull-request` and `--sha` are only for other CI systems;
`--no-pull-request` keeps the review off the pull request. Exit status: 0
when the review is done; 1 with --fail-on-findings when it has findings; 2 when the run
could not be made or nothing could be replayed.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
import traceback
from collections.abc import Callable
from typing import Any

import requests

from .addresses import allowed_url, refused_message

DEFAULT_ENDPOINT = "https://api.unfinishedmachines.com/v1"
PULL = re.compile(r"^([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)#(\d+)$")


REPO = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
SHA = re.compile(r"^[0-9a-fA-F]{7,64}$")


class Problem(Exception):
    pass


def pull_request_from_env(env: Any = None) -> dict[str, Any] | None:
    """The pull request a CI job is running for, from what GitHub Actions puts in the
    environment; None when the job is not for a pull request."""
    env = os.environ if env is None else env
    repo = env.get("GITHUB_REPOSITORY") or ""
    found = re.match(r"^refs/pull/(\d+)/", env.get("GITHUB_REF") or "")
    number, sha = int(found.group(1)) if found else 0, ""
    if env.get("GITHUB_EVENT_PATH"):
        try:
            with open(env["GITHUB_EVENT_PATH"], encoding="utf-8") as held:
                pull = json.load(held).get("pull_request")
        except (OSError, ValueError, AttributeError):
            pull = None
        if isinstance(pull, dict):
            if isinstance(pull.get("number"), int) and not isinstance(pull["number"], bool) and pull["number"] > 0:
                number = pull["number"]
            head = pull.get("head")
            if isinstance(head, dict) and isinstance(head.get("sha"), str):
                sha = head["sha"]                    # the commit pushed, not the merge commit
    sha = sha or env.get("GITHUB_SHA") or ""
    if not REPO.match(repo) or not number or not SHA.match(sha):
        return None
    return {"repo": repo, "number": number, "head_sha": sha}


def load(entry: str) -> Callable[[dict[str, Any]], Any]:
    """The function `module:function` names. The working directory is searched first."""
    module_name, _, name = entry.partition(":")
    if not module_name or not name:
        raise Problem("--entry must be module:function, such as my_agent.replay:replay")
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    try:
        target: Any = importlib.import_module(module_name)
        for part in name.split("."):
            target = getattr(target, part)
    except Exception as exc:  # noqa: BLE001
        raise Problem(f"could not load {entry}: {type(exc).__name__}: {exc}") from exc
    if not callable(target):
        raise Problem(f"{entry} is not a function")
    return target


def answer_of(result: Any) -> dict[str, Any]:
    """What the entry function returned, as the result the server takes."""
    if isinstance(result, str):
        return {"output": result}
    if isinstance(result, dict) and isinstance(result.get("output"), str):
        out: dict[str, Any] = {"output": result["output"]}
        if isinstance(result.get("tool_calls"), list):
            out["tool_calls"] = [t for t in result["tool_calls"] if isinstance(t, dict)]
        if isinstance(result.get("model"), str):
            out["model"] = result["model"]
        return out
    return {"error": 'the entry function must return text, or an object with a text "output"'}


class Server:
    def __init__(self, endpoint: str, key: str, timeout: float):
        self.endpoint, self.timeout = endpoint.rstrip("/"), timeout
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {key}",
                                     "User-Agent": "unfinished-machines-python-simulate/1"})

    def post(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            # Never to another address: the key goes to the endpoint only.
            response = self.session.post(f"{self.endpoint}/{path}", json=body or {}, timeout=self.timeout,
                                         allow_redirects=False)
        except requests.RequestException as exc:
            raise Problem(f"could not reach the server ({type(exc).__name__})") from None
        if 300 <= response.status_code < 400:
            raise Problem(f"the server answered {response.status_code}, a redirect; redirects are not "
                          f"followed. Check UM_ENDPOINT")
        try:
            data = response.json()
        except ValueError:
            data = {}
        if not response.ok:
            message = (data.get("error") or {}).get("message") if isinstance(data, dict) else None
            raise Problem(f"the server answered {response.status_code}: {message or response.text[:200]}")
        return data


def simulate(args: argparse.Namespace) -> int:
    key = args.read_key or os.environ.get("UM_READ_KEY")
    if not key:
        print("set UM_READ_KEY (a read key of the project), or pass --read-key", file=sys.stderr)
        return 2
    endpoint = (args.endpoint or os.environ.get("UM_ENDPOINT") or DEFAULT_ENDPOINT).rstrip("/")
    if not allowed_url(endpoint, None):
        print(refused_message(endpoint), file=sys.stderr)
        return 2
    try:
        entry = load(args.entry)
        opening: dict[str, Any] = {"agent": args.agent}
        if args.events is not None:
            opening["events"] = args.events
        if args.label:
            opening["label"] = args.label
        here = None if args.no_pull_request else pull_request_from_env()
        if args.pull_request:
            found = PULL.match(args.pull_request)
            same = (found is not None and here is not None and here["repo"].lower() == found.group(1).lower()
                    and here["number"] == int(found.group(2)))
            sha = args.sha or (here["head_sha"] if same and here else None)
            if found is None or not sha:
                raise Problem("--pull-request must be owner/repo#number, and needs --sha with the "
                              "commit that is checked out")
            opening["pull_request"] = {"repo": found.group(1), "number": int(found.group(2)), "head_sha": sha}
        elif here:
            opening["pull_request"] = {**here, **({"head_sha": args.sha} if args.sha else {})}
        server = Server(endpoint, key, args.timeout)
        run = server.post("simulations/client-runs", opening)
        run_id = run["run_id"]
        try:
            for replay in run["replays"]:
                base = f"simulations/client-runs/{run_id}/replays/{replay['replay_id']}"
                server.post(f"{base}/start")
                # The tools token goes only to the server this command was pointed at.
                simulation = {"run_id": run_id, "replay_id": replay["replay_id"],
                              "production_event_id": replay["production_event_id"],
                              "tools_url": f"{endpoint}/simulations/tools",
                              "tools_token": run["tools_token"]}
                if run.get("pull_request"):
                    simulation["pull_request"] = run["pull_request"]
                request = {"input": replay["input"], "event": run["event"], "simulation": simulation}
                try:
                    result = answer_of(entry(request))
                except Exception as exc:  # noqa: BLE001 - the agent failing is a result, not a crash
                    if not args.json:
                        traceback.print_exc(file=sys.stderr)
                    result = {"error": f"the agent raised {type(exc).__name__}: {exc}"[:500]}
                server.post(f"{base}/result", result)
        finally:
            finished = server.post(f"simulations/client-runs/{run_id}/finish")
    except Problem as exc:
        print(str(exc), file=sys.stderr)
        return 2
    review = finished["run"]
    if args.json:
        print(json.dumps(finished, indent=2))
    else:
        print(finished["review"])
        context = review.get("context") or {}
        if context.get("comment_url"):
            print(f"\nPosted on the pull request: {context['comment_url']}")
        elif context.get("comment_error"):
            print(f"\n{context['comment_error']}", file=sys.stderr)
    if review["result"] in ("incomplete", "failed"):
        return 2
    return 1 if args.fail_on_findings and finished["findings"] else 0


def add_parser(commands: Any) -> None:
    one = commands.add_parser("simulate", help="replay production events against the agent in this checkout",
                              description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    one.add_argument("--agent", required=True, help="the simulation agent's name in the project")
    one.add_argument("--entry", required=True, help="module:function that runs the agent for one replay")
    one.add_argument("--events", type=int, help="how many production events to replay, 1 to 10 "
                                                "(default: the agent's setting)")
    one.add_argument("--pull-request", help="owner/repo#number: post the review on this pull request "
                                            "(default in GitHub Actions: the pull request the job is for)")
    one.add_argument("--sha", help="the commit that is checked out (needed with --pull-request outside "
                                   "GitHub Actions)")
    one.add_argument("--no-pull-request", action="store_true",
                     help="do not name the pull request the CI job is for")
    one.add_argument("--label", help="a name for the run")
    one.add_argument("--fail-on-findings", action="store_true",
                     help="exit 1 when the review has high or medium findings")
    one.add_argument("--read-key", help="default: UM_READ_KEY")
    one.add_argument("--endpoint", help=f"default: UM_ENDPOINT, else {DEFAULT_ENDPOINT}")
    one.add_argument("--timeout", type=float, default=60.0, help="seconds to wait for the server (default 60)")
    one.add_argument("--json", action="store_true", help="print the server's answer as JSON")
    one.set_defaults(run=simulate)
