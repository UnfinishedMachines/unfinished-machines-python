"""`python -m unfinished_machines simulate`: the real command, against the test server,
running an agent function from a file as a CI job would."""

import json
import os
import subprocess
import sys
import textwrap
import uuid

import pytest
import requests

AGENT = '''
    import os
    from unfinished_machines.simulation import Simulation

    def replay(body):
        sim = Simulation.from_request(body, server=os.environ["UM_ENDPOINT"])
        assert sim is not None and sim.event == "{event}"
        order = sim.input.split()[-1].rstrip("?")
        status = sim.tool_or("lookup_order", {{"order_id": order}}, lambda: 1 / 0)   # production's result
        {extra}
        return {{"output": "It has " + status + ".", "tool_calls": sim.tool_calls}}

    def crash(body):
        raise RuntimeError("no database here")

    def text(body):
        return "It has shipped."
'''


@pytest.fixture
def project(server, tmp_path):
    """Production events of one agent, a simulation agent with no address, and a checkout."""
    if server.services is None:
        pytest.skip("needs the local test server")
    event = "support_" + uuid.uuid4().hex[:6]
    ids = [f"{event}-{i}" for i in range(2)]
    sent = requests.post(f"{server.url}/events/track", headers={"Authorization": f"Bearer {server.write_key}"}, json=[
        {"event_id": event_id, "user_id": "u", "event": event,
         "ai_data": {"input": f"Where is my order A-100{i}?", "output": "It has shipped.", "model": "gpt-4o",
                     "tool_calls": [{"name": "lookup_order", "input": {"order_id": f"A-100{i}"}, "output": "shipped"}]}}
        for i, event_id in enumerate(ids)], timeout=10)
    assert sent.ok, sent.text
    for event_id in ids:
        assert server.until(event_id, lambda e: e.get("status") == "complete" and e.get("spans")) is not None
    project_id = server.services.accounts.lookup(server.read_key).project_id
    slug = "ci-" + uuid.uuid4().hex[:6]
    server.services.simulations.save_agent(project_id, slug, event, "", None, 10, "test")

    def write(extra="pass"):
        (tmp_path / "my_agent.py").write_text(textwrap.dedent(AGENT.format(event=event, extra=extra)))

    def simulate(*args, key=None, ci=None):
        env = {**os.environ, "UM_ENDPOINT": server.url, "UM_READ_KEY": key or server.read_key}
        for name in ("UM_WRITE_KEY", "GITHUB_REPOSITORY", "GITHUB_REF", "GITHUB_EVENT_PATH", "GITHUB_SHA"):
            env.pop(name, None)
        env.update(ci or {})
        return subprocess.run([sys.executable, "-m", "unfinished_machines", "simulate", "--agent", slug, *args],
                              cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    write()
    return type("Project", (), {"slug": slug, "ids": ids, "write": staticmethod(write), "dir": tmp_path,
                                "simulate": staticmethod(simulate), "id": project_id})


def test_an_unchanged_agent_passes_and_a_changed_one_fails_the_job(server, project):
    same = project.simulate("--entry", "my_agent:replay", "--fail-on-findings")
    assert same.returncode == 0, same.stderr
    assert "### Simulation review: `" + project.slug + "` — No findings" in same.stdout
    assert "2 of 2 production events were replayed against the agent as built in CI" in same.stdout
    assert "Tool results simulated from production: 2." in same.stdout and "Nothing was flagged." in same.stdout
    assert "um_sim_" not in same.stdout + same.stderr and server.read_key not in same.stdout + same.stderr

    # The change: the agent now also calls a tool that fails.
    project.write('sim.tool_calls.append({"name": "refund", "error": "card declined"})')
    changed = project.simulate("--entry", "my_agent:replay", "--fail-on-findings", "--events", "1")
    assert changed.returncode == 1, changed.stderr
    assert "— High severity" in changed.stdout and "1 of 1 production events" in changed.stdout
    # The review is what the server would post on a pull request: kinds of flag, and no names.
    assert "- High: a tool call failed that did not fail in production" in changed.stdout
    assert "- Medium: the tools used are different" in changed.stdout
    # Without the flag the review is printed and the job goes on.
    assert project.simulate("--entry", "my_agent:replay", "--events", "1").returncode == 0

    # As JSON, and stored on the server as a run like any other.
    told = project.simulate("--entry", "my_agent:text", "--json", "--label", "nightly")
    assert told.returncode == 0, told.stderr
    answer = json.loads(told.stdout)
    assert (answer["run"]["source"], answer["run"]["label"], answer["run"]["created_by"]) == ("ci", "nightly", "ci")
    assert answer["findings"] is True and answer["run"]["result"] == "medium"          # no tool was called
    stored = server.services.simulations.run(project.id, answer["run"]["id"])
    assert stored["status"] == "done" and [r["event_id"] for r in stored["replays"]] == [
        r["event_id"] for r in answer["run"]["replays"]]


def test_a_pull_request_is_named_and_what_cannot_run_is_an_error(server, project):
    named = project.simulate("--entry", "my_agent:replay", "--pull-request", "acme/agent#12",
                             "--sha", "1111111aaaaaaa", "--json")
    assert named.returncode == 0, named.stderr
    run = json.loads(named.stdout)["run"]
    assert run["source"] == "pull_request" and run["context"]["pull_request"]["head_sha"] == "1111111aaaaaaa"
    assert "not linked" in run["context"]["comment_error"]           # this test server has no GitHub connection

    crashed = project.simulate("--entry", "my_agent:crash")
    assert crashed.returncode == 2 and "— Incomplete" in crashed.stdout
    assert "2 could not be replayed. The full review says why." in crashed.stdout
    for args, why in ((("--entry", "my_agent:nothing"), "could not load my_agent:nothing"),
                      (("--entry", "my_agent"), "--entry must be module:function"),
                      (("--entry", "my_agent:replay", "--pull-request", "acme/agent#12"), "needs --sha"),
                      (("--entry", "my_agent:replay", "--events", "50"), "events must be 1 to 10")):
        refused = project.simulate(*args)
        assert refused.returncode == 2 and why in refused.stderr, (args, refused.stderr)
    # A write key is refused: it must not be able to read production inputs.
    wrong = project.simulate("--entry", "my_agent:replay", key=server.write_key)
    assert wrong.returncode == 2 and "403" in wrong.stderr and "Where is my order" not in wrong.stdout + wrong.stderr


def test_the_pull_request_is_read_from_the_ci_job(server, project):
    from unfinished_machines.simulate_cli import pull_request_from_env
    event = project.dir / "event.json"
    event.write_text(json.dumps({"pull_request": {"number": 12, "head": {"sha": "1111111aaaaaaa"}}}))
    actions = {"GITHUB_REPOSITORY": "acme/agent", "GITHUB_REF": "refs/pull/12/merge",
               "GITHUB_EVENT_PATH": str(event), "GITHUB_SHA": "9999999fffffff"}
    found = project.simulate("--entry", "my_agent:replay", "--json", ci=actions)
    assert found.returncode == 0, found.stderr
    run = json.loads(found.stdout)["run"]
    # The head commit from the event, not the merge commit GITHUB_SHA names.
    assert run["source"] == "pull_request" and run["context"]["pull_request"] == {
        "repo": "acme/agent", "number": 12, "head_sha": "1111111aaaaaaa", "title": "", "url": ""}
    # The flags win, --sha alone replaces the commit, and --no-pull-request keeps the review off it.
    named = json.loads(project.simulate("--entry", "my_agent:text", "--json", "--pull-request", "acme/other#3",
                                        "--sha", "2222222bbbbbbb", ci=actions).stdout)["run"]
    assert (named["context"]["pull_request"]["repo"], named["context"]["pull_request"]["head_sha"]) == (
        "acme/other", "2222222bbbbbbb")
    same = json.loads(project.simulate("--entry", "my_agent:text", "--json", "--pull-request", "acme/agent#12",
                                       ci=actions).stdout)["run"]
    assert same["context"]["pull_request"]["head_sha"] == "1111111aaaaaaa"
    off = json.loads(project.simulate("--entry", "my_agent:text", "--json", "--no-pull-request", ci=actions).stdout)["run"]
    assert off["source"] == "ci" and "pull_request" not in off["context"]
    # A push to a branch is not a pull request; without the event file the checked-out commit is used.
    assert pull_request_from_env({"GITHUB_REPOSITORY": "acme/agent", "GITHUB_REF": "refs/heads/main",
                                  "GITHUB_SHA": "9999999fffffff"}) is None
    assert pull_request_from_env({"GITHUB_REPOSITORY": "acme/agent", "GITHUB_REF": "refs/pull/7/merge",
                                  "GITHUB_SHA": "9999999fffffff"}) == {
        "repo": "acme/agent", "number": 7, "head_sha": "9999999fffffff"}
    assert pull_request_from_env({**actions, "GITHUB_REPOSITORY": "not a repo"}) is None
    assert pull_request_from_env({**actions, "GITHUB_EVENT_PATH": str(project.dir / "absent.json")}) == {
        "repo": "acme/agent", "number": 12, "head_sha": "9999999fffffff"}
