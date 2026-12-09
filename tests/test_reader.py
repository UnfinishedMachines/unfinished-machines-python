import csv
import io
import json

import pytest
import requests

from unfinished_machines import ReadError, Reader


@pytest.fixture(scope="module")
def seeded(server):
    """45 events for one user, 30 of which share one timestamp."""
    auth = {"Authorization": f"Bearer {server.write_key}"}
    events = [{"event_id": f"rd-{i:02d}", "user_id": "reader_user", "event": "chat",
               "timestamp": "2026-12-03T10:00:00Z" if i < 30 else f"2026-12-03T11:00:{i - 30:02d}Z",
               "ai_data": {"input": f"question {i}", "output": "answer", "convo_id": "rd-convo"}}
              for i in range(45)]
    assert requests.post(f"{server.url}/events/track", headers=auth, json=events,
                         timeout=10).json()["accepted"] == 45
    requests.post(f"{server.url}/users/identify", headers=auth, timeout=10,
                  json=[{"user_id": "reader_user", "traits": {"plan": "pro"}}])
    reader = Reader(server.read_key, endpoint=server.url)
    assert reader.event("rd-44", wait=10) is not None
    for _ in range(100):
        if reader.count(user_id="reader_user") == 45 and reader.user("reader_user")["traits"]:
            break
    return reader


def test_paging_reads_every_event_once(seeded):
    reader = seeded
    ids = [e["event_id"] for e in reader.events(user_id="reader_user", page_size=7)]
    assert len(ids) == 45 and len(set(ids)) == 45                 # none skipped, none repeated
    assert ids[:2] == ["rd-44", "rd-43"]                          # newest first
    assert ids[15:] == [f"rd-{i:02d}" for i in range(30)]         # ties in a stable order
    assert len(list(reader.events(user_id="reader_user", limit=10, page_size=4))) == 10
    assert list(reader.events(user_id="nobody")) == []


def test_the_other_reads(seeded):
    reader = seeded
    assert reader.count(user_id="reader_user", q="question 4") == 6     # 4 and 40 to 44
    event = reader.event("rd-00")
    assert event["ai_data"]["input"] == "question 0" and event["spans"] == []
    assert reader.event("no-such-event") is None
    assert reader.check("rd-00")["checks"][0]["passed"] is True
    assert sum(p["count"] for p in reader.timeseries(user_id="reader_user")) == 45
    assert reader.user("reader_user")["traits"] == {"plan": "pro"} and reader.user("nobody") is None
    assert [u["user_id"] for u in reader.users(q="reader_")] == ["reader_user"]
    assert len(reader.conversation("rd-convo")) == 45
    assert reader.spans(event_id="rd-00") == []
    assert isinstance(reader.indicators(), list) and isinstance(reader.issues("open"), list)
    assert reader.usage(start="2026-12-01T00:00:00Z")["currency"] == "USD"
    assert reader.datasets() == []
    assert isinstance(reader.tools(), list)
    assert reader.compare("no_such_property")["groups"] == []
    assert reader.count(**{"prop.no_such_property": "x"}) == 0
    assert reader.brief("week")["text"].startswith("Weekly brief for")
    with pytest.raises(ReadError) as missing:
        reader.dataset("00000000-0000-0000-0000-000000000000")
    assert missing.value.status == 404
    lines = reader.export(user_id="reader_user", limit=3).splitlines()
    assert [json.loads(line)["event_id"] for line in lines] == ["rd-44", "rd-43", "rd-42"]
    rows = list(csv.DictReader(io.StringIO(reader.export("csv", user_id="reader_user", limit=2))))
    assert rows[0]["input"] == "question 44"


def test_errors_are_raised_with_their_cause(server, monkeypatch):
    with pytest.raises(ReadError) as bad_key:
        Reader("um_rk_wrong", endpoint=server.url).count()
    assert (bad_key.value.status, bad_key.value.code) == (401, "unauthorized")
    assert "um_rk_wrong" not in str(bad_key.value)
    with pytest.raises(ReadError) as wrong_kind:
        Reader(server.write_key, endpoint=server.url).count()
    assert wrong_kind.value.status == 403
    with pytest.raises(ReadError) as bad_query:
        Reader(server.read_key, endpoint=server.url).count(start="yesterday")
    assert bad_query.value.status == 400 and "ISO-8601" in bad_query.value.message
    with pytest.raises(ReadError) as down:
        Reader("um_rk_x", endpoint="http://127.0.0.1:1/v1", timeout=1).count()
    assert down.value.status == 0 and down.value.code == "unreachable"
    monkeypatch.delenv("UM_READ_KEY", raising=False)
    with pytest.raises(ValueError, match="no read key"):
        Reader()
