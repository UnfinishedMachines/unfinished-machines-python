import asyncio

import pytest

import unfinished_machines as um


@um.tool
def lookup_order(order_id: str, verbose: bool = False) -> dict:
    return {"status": "shipped", "order": order_id}


@um.tool("charge_card")
def pay(amount: int) -> str:
    raise RuntimeError("declined")


@um.task(name="plan")
def make_plan(goal: str) -> str:
    return lookup_order("A-1001")["status"]


@um.tool
async def fetch(url: str) -> str:
    await asyncio.sleep(0.01)
    return "page for " + url


class Mailer:
    @um.tool
    def send(self, to: str) -> bool:
        return True


def test_tools_and_tasks_record_spans_in_the_current_turn(server, client):
    assert um.current() is None
    assert lookup_order("no-turn") == {"status": "shipped", "order": "no-turn"}   # just runs

    turn = client.begin("user_1", "agent_run", input="where is my order")
    assert um.current() is turn
    assert make_plan("find it") == "shipped"
    with pytest.raises(RuntimeError, match="declined"):
        pay(5)
    assert asyncio.run(fetch("https://example.com")) == "page for https://example.com"
    assert Mailer().send("ada") is True
    turn.finish(output="shipped")
    assert um.current() is None
    assert client.flush()

    got = server.until(turn.event_id, lambda e: len(e["spans"]) == 5)
    spans = {s["name"]: s for s in got["spans"]}
    assert sorted(spans) == ["charge_card", "fetch", "lookup_order", "plan", "send"]
    assert spans["plan"]["kind"] == "task" and spans["plan"]["input"] == '{"goal": "find it"}'
    assert spans["plan"]["output"] == "shipped"
    assert spans["lookup_order"]["parent_span_id"] == spans["plan"]["span_id"]
    assert spans["lookup_order"]["input"] == '{"order_id": "A-1001"}'
    assert spans["lookup_order"]["output"] == '{"status": "shipped", "order": "A-1001"}'
    assert spans["charge_card"]["status"] == "error" and spans["charge_card"]["input"] == '{"amount": 5}'
    assert spans["fetch"]["output"] == "page for https://example.com"
    assert spans["send"]["input"] == '{"to": "ada"}'                  # no self
    assert lookup_order.__name__ == "lookup_order"


def test_the_interaction_decorator_records_a_turn(server, client):
    @um.interaction("support_agent", input_arg="message", convo_id_arg="thread", client=client)
    def answer(user_id: str, message: str, thread: str) -> str:
        um.current().set_property("step", "answered")
        return lookup_order("A-7")["status"]

    @um.interaction("support_agent", user_id="system", client=client)
    async def broken() -> str:
        raise ValueError("no model")

    assert answer("user_42", "Where is my order?", thread="t1") == "shipped"
    with pytest.raises(ValueError):
        asyncio.run(broken())
    assert um.current() is None
    assert client.flush()

    event_id = server.events(user_id="user_42")[0]["event_id"]
    got = server.until(event_id, lambda e: e["status"] == "complete" and e["spans"])
    assert got["event"] == "support_agent"
    assert got["ai_data"] == {"input": "Where is my order?", "output": "shipped", "convo_id": "t1"}
    assert got["properties"]["step"] == "answered"
    assert [s["name"] for s in got["spans"]] == ["lookup_order"]

    event = server.events(user_id="system", status="complete")[0]
    assert event["status"] == "complete" and event["properties"]["error"] == "ValueError: no model"


def test_a_missing_user_id_does_not_break_the_function(client, caplog):
    @um.interaction("support_agent", client=client)
    def answer(message: str) -> str:
        return "still works"

    assert answer("hi") == "still works"
    assert "non-blank user_id" in caplog.text
