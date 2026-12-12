"""Model calls made with the OpenAI and Anthropic clients are captured without
any code, through OpenLLMetry's instrumentation. The model API is a local stub."""

import json

from unfinished_machines import Client


def test_openai_and_anthropic_calls_are_captured(server, model_api):
    import anthropic
    import openai

    c = Client(server.write_key, endpoint=server.url, redact_pii=True)
    assert {"openai", "anthropic"} <= set(c._tracing.instrumented)

    turn = c.begin("user_1", "support_agent", input="Where is my order?")
    with turn.task("answer"):
        openai.OpenAI(api_key="test", base_url=model_api + "/v1").chat.completions.create(
            model="gpt-test", messages=[{"role": "system", "content": "Be brief."},
                                        {"role": "user", "content": "Where is my order?"}])
    anthropic.Anthropic(api_key="test", base_url=model_api).messages.create(
        model="claude-test", max_tokens=50,
        messages=[{"role": "user", "content": "Email ada@example.com the tracking link"}])
    turn.finish(output="It arrives Friday.")
    assert c.shutdown()

    # Spans share the queue with events and may be stored before the closing patch.
    got = server.until(turn.event_id, lambda e: len(e["spans"]) == 3 and e["status"] == "complete")
    spans = {s["name"]: s for s in got["spans"]}
    assert sorted(spans) == ["answer", "anthropic.chat", "openai.chat"]
    gpt, claude = spans["openai.chat"], spans["anthropic.chat"]
    assert gpt["kind"] == "llm" and gpt["model"] == "gpt-test"
    assert (gpt["input_tokens"], gpt["output_tokens"]) == (12, 5)
    # The span keeps the messages as the instrumentation recorded them.
    assert [m["role"] for m in json.loads(gpt["input"])] == ["system", "user"]
    # Instrumentation before 0.60 (all that installs on Python 3.9) keeps plain content.
    answer = json.loads(gpt["output"])[0]
    assert (answer["parts"][0]["content"] if "parts" in answer else answer["content"]) == "It arrives Friday."
    assert gpt["parent_span_id"] == spans["answer"]["span_id"]          # nested in the task
    assert claude["model"] == "claude-test" and claude["input_tokens"] == 20
    # Client-side redaction covers spans made by the instrumentation too.
    assert "ada@example.com" not in json.dumps(claude)
    assert "Email <REDACTED_EMAIL> the tracking link" in claude["input"]
    answer = json.loads(claude["output"])[0]
    assert "<REDACTED_EMAIL>" in json.dumps(answer) and "ada@example.com" not in json.dumps(answer)
    if "parts" in answer:
        assert answer["parts"][0]["content"] == "Sent to <REDACTED_EMAIL>."
    assert {s["user_id"] for s in got["spans"]} == {"user_1"}
    # The Anthropic client's own span for the same call is not sent twice.
    assert sum(s["input_tokens"] for s in got["spans"]) == 32

    # The event takes its model from its model calls a moment after they are stored.
    server.until(turn.event_id, lambda e: e["ai_data"].get("model") == "claude-test")
    check = __import__("requests").get(
        f"{server.url}/events/{turn.event_id}/check",
        headers={"Authorization": f"Bearer {server.read_key}"}, timeout=10).json()
    # The model check passes from the captured calls alone: no set_model() was needed. The
    # event names no model of its own, so it has the model of the last of its two model calls.
    assert check["status"] == "passed" and check["checks"][2]["detail"] == "The model is 'claude-test'."
    assert server.event(turn.event_id)["ai_data"]["model"] == "claude-test"


def test_instrumentation_can_be_turned_off_or_limited(server):
    assert Client(server.write_key, endpoint=server.url, instrument=False)._tracing.instrumented == []
    only = Client(server.write_key, endpoint=server.url, instrument=["openai"])
    assert only._tracing.instrumented == ["openai"]


def test_empty_middleware_hook_spans_are_not_sent():
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.trace import Status, StatusCode

    from unfinished_machines.tracing import _Outgoing

    sent = []

    def keep(entry):
        sent.extend(s["name"] for scope in entry["scopeSpans"] for s in scope["spans"])

    provider = TracerProvider()
    provider.add_span_processor(_Outgoing(keep, lambda: None, redact_pii=False))
    hooks = provider.get_tracer("opentelemetry.instrumentation.langchain")
    other = provider.get_tracer("my.app")
    with hooks.start_as_current_span("LangGraph"):
        with hooks.start_as_current_span("execute_task TodoMiddleware.before_model"):
            with hooks.start_as_current_span("TodoMiddleware.before_model"):
                pass                                            # empty, twice over: neither is sent
        with hooks.start_as_current_span("SummarizationMiddleware.before_model"):
            with hooks.start_as_current_span("ChatOpenAI.chat"):
                pass                                            # it did something: kept, with its call
        with hooks.start_as_current_span("GuardMiddleware.after_model") as failed:
            failed.set_status(Status(StatusCode.ERROR, "blocked"))
        with other.start_as_current_span("Cache.before_model"):
            pass                                                # not LangChain's: kept
    assert sent == ["ChatOpenAI.chat", "SummarizationMiddleware.before_model", "GuardMiddleware.after_model",
                    "Cache.before_model", "LangGraph"]
