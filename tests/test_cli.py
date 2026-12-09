"""The command-line tool: sign up, send a turn, check it."""
import json
import os
import subprocess
import sys

import pytest


def run(server, *args, **env):
    return subprocess.run([sys.executable, "-m", "unfinished_machines", *args], capture_output=True,
                          text=True, timeout=60, env={**os.environ, "UM_ENDPOINT": server.url, **env})


def test_sign_up_send_a_turn_and_check(server):
    if server.services is None:
        pytest.skip("needs the in-process server: sign-ups from one address are limited to five an hour")
    made = run(server, "signup", "--org-name", "CLI test", "--source", "pytest", "--json")
    assert made.returncode == 0, made.stderr
    got = json.loads(made.stdout)
    key = got["write_key"]
    assert got["env_var"] == "UM_WRITE_KEY" and "/#/claim/" in got["claim_url"]

    nothing = run(server, "check", UM_WRITE_KEY=key)
    assert (nothing.returncode, nothing.stdout.splitlines()[0]) == (1, "no_events")

    code = ("from unfinished_machines import Client\n"
            "c = Client()\n"
            "c.track_ai(user_id='user_cli_1', event='chat', input='hi', output='hello', model='m-1')\n"
            "c.shutdown()\n")
    sent = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                          env={**os.environ, "UM_ENDPOINT": server.url, "UM_WRITE_KEY": key})
    assert sent.returncode == 0, sent.stderr
    server.services.worker().drain()
    checked = run(server, "check", "--json", UM_WRITE_KEY=key)
    assert checked.returncode in (0, 1), checked.stderr
    answer = json.loads(checked.stdout)
    assert answer["status"] in ("healthy", "needs_attention") and answer["event_id"]
    assert (checked.returncode == 0) == (answer["status"] == "healthy")

    # The plain output is the line to put in the environment, and the link for a person.
    plain = run(server, "signup", "--org-name", "CLI test 2")
    assert plain.stdout.startswith("UM_WRITE_KEY=um_wk_") and "/#/claim/" in plain.stdout


def test_problems_are_said_plainly(server):
    refused = run(server, "signup", "--org-name", "")
    assert refused.returncode == 2 and "400" in refused.stderr
    assert run(server, "check", UM_WRITE_KEY="").returncode == 2
    wrong = run(server, "check", "--write-key", "um_wk_nope")
    assert wrong.returncode == 2 and "401" in wrong.stderr
    down = run(server, "check", "--write-key", "um_wk_x", "--endpoint", "http://127.0.0.1:9/v1")
    assert down.returncode == 2 and "could not reach the server" in down.stderr
