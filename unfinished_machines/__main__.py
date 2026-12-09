"""A small command-line tool for coding agents that set a project up.

    unfinished-machines signup --org-name "Acme"    make an organisation and a write key
    unfinished-machines check                       is the newest event complete?
    unfinished-machines simulate                    replay production events against this checkout
    unfinished-machines resend DIR                  send again what UM_FAILED_DIR kept

`signup` prints the write key and the claim link, as JSON with --json. `check`
reads UM_WRITE_KEY and exits 0 when the event is healthy, 1 when it is not, 2 on
an error. Both read the server from UM_ENDPOINT.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import requests

from .addresses import allowed_url, refused_message

DEFAULT_ENDPOINT = "https://api.unfinishedmachines.com/v1"


def _endpoint(given: str | None) -> str:
    return (given or os.environ.get("UM_ENDPOINT") or DEFAULT_ENDPOINT).rstrip("/")


class _Refused(Exception):
    pass


def _checked(given: str | None) -> str:
    """The endpoint, if a key may go there (https, or http to a local host)."""
    endpoint = _endpoint(given)
    if not allowed_url(endpoint, None):
        raise _Refused(refused_message(endpoint))
    return endpoint


def _answer(response: requests.Response) -> tuple[dict[str, Any], str | None]:
    """The JSON body, and the error message if the request was refused."""
    if 300 <= response.status_code < 400:
        return {}, (f"the server answered {response.status_code}, a redirect; redirects are not "
                    f"followed. Check UM_ENDPOINT or --endpoint")
    try:
        body = response.json()
    except ValueError:
        body = {}
    if response.ok:
        return body, None
    message = (body.get("error") or {}).get("message") if isinstance(body, dict) else None
    return {}, f"the server answered {response.status_code}: {message or response.text[:200]}"


def signup(args: argparse.Namespace) -> int:
    payload = {"org_name": args.org_name, **({"source": args.source} if args.source else {})}
    try:
        # The answer holds a new write key: it must not cross the network in the clear.
        got, problem = _answer(requests.post(f"{_checked(args.endpoint)}/agent/signup",
                                             json=payload, timeout=30, allow_redirects=False))
    except _Refused as exc:
        got, problem = {}, str(exc)
    except requests.RequestException as exc:
        got, problem = {}, f"could not reach the server: {type(exc).__name__}"
    if problem:
        print(problem, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(got, indent=2))
        return 0
    print(f"{got['env_var']}={got['write_key']}")
    print(f"UM_ENDPOINT={got['endpoint']}")
    print()
    print("Save the write key in the app's environment; do not commit it.")
    print(f"Give this link to the person you are working for. It works once, for "
          f"{got['claim_expires_in_hours']} hours:")
    print(got["claim_url"])
    return 0


def check(args: argparse.Namespace) -> int:
    key = args.write_key or os.environ.get("UM_WRITE_KEY")
    if not key:
        print("set UM_WRITE_KEY, or pass --write-key", file=sys.stderr)
        return 2
    try:
        got, problem = _answer(requests.get(f"{_checked(args.endpoint)}/agent/integration-check",
                                            headers={"Authorization": f"Bearer {key}"}, timeout=30,
                                            allow_redirects=False))
    except _Refused as exc:
        got, problem = {}, str(exc)
    except requests.RequestException as exc:
        got, problem = {}, f"could not reach the server: {type(exc).__name__}"
    if problem:
        print(problem, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(got, indent=2))
    else:
        print(got["status"])
        if got.get("fix"):
            print(got["fix"])
    return 0 if got.get("status") == "healthy" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="unfinished-machines", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("signup", help="make an organisation and a write key")
    one.add_argument("--org-name", required=True)
    one.add_argument("--source", help="which agent or tool is signing up")
    one.set_defaults(run=signup)
    two = commands.add_parser("check", help="check the newest event of the project")
    two.add_argument("--write-key", help="default: UM_WRITE_KEY")
    two.set_defaults(run=check)
    for command in (one, two):
        command.add_argument("--endpoint", help=f"default: UM_ENDPOINT, else {DEFAULT_ENDPOINT}")
        command.add_argument("--json", action="store_true", help="print the server's answer as JSON")
    from . import simulate_cli

    simulate_cli.add_parser(commands)
    from . import failed

    failed.add_parser(commands)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
