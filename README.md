# Python SDK

`unfinished-machines` for Python 3.9 or later. It is built on OpenTelemetry.

```sh
pip install unfinished-machines
```

```sh
export UM_WRITE_KEY="um_wk_..."
export UM_ENDPOINT="https://um.example.com/v1"   # your server. Leave unset only for the hosted service
```

**Where it sends.** The SDK sends to `UM_ENDPOINT`, or to the `endpoint` option of `um.init`. With neither, it sends to the hosted service, `https://api.unfinishedmachines.com/v1`. For any other deployment (a server you run, a data plane in your own cloud, a development server) you must set it, to that server's address ending in `/v1`: otherwise your events go to the hosted service, which does not know your key and refuses them.

```python
import unfinished_machines as um

um.init()                      # optional; reads UM_WRITE_KEY
turn = um.begin(user_id="user_123", event="support_agent", input="Where is my order?")
turn.finish(output="It arrives Friday.")
um.flush()
```

## Configuration

`um.init(api_key=None, **options)` sets up the default client. Without it, the client is created on first use from the environment.

| Option | Environment variable | Default | Meaning |
|---|---|---|---|
| `api_key` | `UM_WRITE_KEY` | none | Your project's write key. Without one, nothing is sent and every call does nothing |
| `endpoint` | `UM_ENDPOINT` | `https://api.unfinishedmachines.com/v1` | Where to send. Must be `https://`, unless the host is local. See [Where the key may go](#where-the-key-may-go) |
| `allow_http` | `UM_ALLOW_HTTP` | `False` | Allow a plain `http://` endpoint on any host |
| `disabled` | `UM_DISABLED` | `False` | Send nothing, upload nothing and mirror nothing. Every call does nothing. `UM_DISABLED` takes `1`, `true` or `yes` |
| `failed_dir` | `UM_FAILED_DIR` | none | A directory to keep what is given up on. See [Keeping what is given up on](#keeping-what-is-given-up-on) |
| `project_id` | `UM_PROJECT_ID` | the key's project | A project slug, sent as a header. Must match the key's project |
| `tracing` | | `True` | Record spans. With `False`, tool and task calls do nothing and no model call is recorded, so events have no token counts and no measured [cost](https://unfinishedmachines.com/docs/platform/cost-tracking) |
| `service_name` | | none | The `service.name` on spans, if your app has not set up OpenTelemetry itself |
| `flush_timeout` | | `10.0` | Seconds `flush()` and `shutdown()` may take |
| `max_queue_size` | | `10000` | Items held in memory, spans included. When full, the oldest are dropped and counted |
| `max_queue_bytes` | | `67108864` | Bytes of JSON held in memory (64 MiB). When full, the oldest items are dropped and counted |
| `max_retry_age` | | `300.0` | Seconds an item, or a span, is kept while the server cannot be reached. After that it is dropped and counted |
| `mask` | | none | A function called with each piece of content before it is queued. See [Masking](#masking) |
| `sample_rate` | | `1.0` | The share of events to send, from 0 to 1. See [Sampling](#sampling) |
| `immediate` | | on serverless | Send each item as soon as it is queued. See [Serverless](#serverless-and-signals) |
| `handle_sigterm` | | `True` | Flush on `SIGTERM`. See [Serverless](#serverless-and-signals) |
| `upload_size` | | `10` | Events per request |
| `upload_interval` | | `1.0` | Seconds between sends |
| `uploads` | | `True` | Upload large attachments and long text as objects. See [Large attachments and long text](#large-attachments-and-long-text) |
| `upload_threshold` | | `32768` | Bytes of UTF-8 above which an attachment's string value is uploaded (32 KiB) |
| `redact_pii` | | `False` | Redact emails, card numbers, phone numbers, SSNs and secrets before sending. See [PII redaction](https://unfinishedmachines.com/docs/security/pii-redaction) |
| `instrument` | | `True` | Record calls made with model clients. `False` records none of them. A list such as `["openai"]` records only the clients it names. See [Tracing](https://unfinishedmachines.com/docs/sdk/tracing#model-calls) |

For more than one project in a process, make clients yourself: `um.Client(api_key, **options)` has the same methods as the module.

## Turns

### `um.begin(user_id, event, **fields)`

Opens an event and returns an interaction. The event is sent at once, marked pending.

| Argument | Meaning |
|---|---|
| `user_id` | Required. The end user |
| `event` | Required. A name such as `support_agent` |
| `input` | The user's input |
| `event_id` | Your own ID for the turn. One is made if you omit it |
| `convo_id` | Groups turns into a conversation |
| `model` | The model name |
| `properties` | A dict of anything else |
| `feature_flags` | The feature flags the turn ran with, such as `{"new_prompt": True}`. Each becomes the property `flag.<name>`; see [Compare](https://unfinishedmachines.com/docs/platform/compare) |
| `attachments` | A list of `{"type": "text" or "code" or "image" or "iframe", "value": ..., "name": ..., "role": "input" or "output" or "context"}`. `value` is a string or bytes; for a file, give `"path"` in its place. See [Large attachments and long text](#large-attachments-and-long-text) |
| `timestamp` | An ISO-8601 time, if the turn started earlier than now. The steps recorded in the turn are dated from it; see [a turn recorded after the fact](https://unfinishedmachines.com/docs/sdk/tracing#a-turn-recorded-after-the-fact) |

Model calls made between `begin` and `finish`, in the same thread or async task, are recorded as steps of the turn, with their token counts. See [Model calls](https://unfinishedmachines.com/docs/sdk/tracing#model-calls).

If `user_id` or `event` is blank, an error is logged and the returned interaction does nothing. Your code keeps running.

### The interaction

```python
import unfinished_machines as um

turn = um.begin(user_id="user_123", event="support_agent", input="Cancel my order")
print(turn.event_id)                       # the event's ID

turn.set_property("order_id", "A-1001")
turn.set_properties({"plan": "pro", "region": "eu"})
turn.set_model("claude-fable-5-2")
turn.add_attachments([{"type": "text", "name": "policy", "value": "Orders can be cancelled within 24 hours.", "role": "context"}])

turn.finish(output="Your order is cancelled.")
um.flush()
```

| Method | Meaning |
|---|---|
| `turn.event_id` | The event's ID (an empty string if `begin` failed) |
| `set_input(text)`, `set_model(name)` | Set a field after `begin` |
| `set_property(key, value)`, `set_properties(dict)` | Add properties. Nested dicts merge |
| `add_attachments(list)` | Add attachments |
| `tool(name, input=None)`, `task(name, input=None)`, `track_tool(...)` | Record steps. See [Tracing](https://unfinishedmachines.com/docs/sdk/tracing) |
| `track_model_call(model, input_tokens=None, output_tokens=None, ...)` | Record a model call that has already happened, when nothing records it for you. See [Tracing](https://unfinishedmachines.com/docs/sdk/tracing#a-client-nothing-records) |
| `finish(output=None, model=None, properties=None)` | Close the event |

The decorators `@um.tool`, `@um.task` and `@um.interaction`, and `um.current()`, are described under [Tracing](https://unfinishedmachines.com/docs/sdk/tracing#decorators).

An interaction is also a context manager. It finishes when the block ends, and if the block raises it records the error in the `error` property first:

```python
import unfinished_machines as um

with um.begin(user_id="user_123", event="support_agent", input="Cancel my order") as turn:
    turn.set_property("order_id", "A-1001")
    turn.finish(output="Your order is cancelled.")
um.flush()
```

### `um.resume(event_id, user_id=None, event=None, convo_id=None)`

Returns an interaction for an event that another process began. It sends nothing until you call a method on it. See [a turn that spans processes](https://unfinishedmachines.com/docs/sandboxes#a-turn-that-spans-processes).

## One-shot events

### `um.track_ai(user_id, event, **fields)`

Sends a complete event in one call and returns its ID. Needs an `input` or an `output`.

```python
import unfinished_machines as um

event_id = um.track_ai(
    user_id="user_123",
    event="support_agent",
    input="Where is my order?",
    output="It arrives Friday.",
    model="claude-fable-5-2",
    convo_id="conversation_42",
    properties={"plan": "pro"},
    tool_calls=[{"name": "lookup_order", "input": "A-1001", "output": "shipped", "duration_ms": 120}],
)
um.flush()
```

Fields: `input`, `output`, `event_id`, `model`, `convo_id`, `properties`, `attachments`, `tool_calls`, `timestamp`. A tool call has `name` and optionally `id`, `input`, `output`, `error`, `duration_ms`, `timestamp`.

An event sent this way has no model calls, so it has no token counts and its cost can only be estimated. A model call your app made before `track_ai` was outside any turn, and is not recorded. To record a turn with its model calls, use `begin` and `finish`; `begin` takes a `timestamp` for [a turn recorded after the fact](https://unfinishedmachines.com/docs/sdk/tracing#a-turn-recorded-after-the-fact).

## Large attachments and long text

An event is at most 1 MiB. Larger content is uploaded as an object from the background thread, and the event names it. Your call returns before any of it is read, hashed or sent.

```python
import unfinished_machines as um

um.track_ai(
    user_id="user_123",
    event="support_agent",
    input="What does this receipt say?",
    output="Two coffees, 7.40 in total.",
    attachments=[{"type": "image", "name": "receipt.png", "value": b"\x89PNG\r\n\x1a\n", "role": "input"}],
)
um.flush()
```

| Uploaded | Detail |
|---|---|
| Bytes | An attachment whose `value` is `bytes`, a `bytearray` or a `memoryview` |
| A file | An attachment with `"path": "report.pdf"` in place of `value`. The file is read by the sender, not by your call. `name` defaults to the file's name |
| A long string | An attachment whose `value` is over `upload_threshold`. A base64 `data:` address is uploaded as the bytes it holds |
| A long input or output | Text over 1,000,000 characters is cut in the event, and the whole text is attached as `input.txt` or `output.txt`. The same is done when an event would be over 1 MiB, the most the server takes for one event: the longest of its input and output is cut until the event fits. Either way the cut text ends in `…[truncated]` and the event's properties hold `um.truncated: true`, as when the server cuts an event |

The type sent with an object is the attachment's `"content_type"` if it has one, or else the type its name suggests.

| Behaviour | Detail |
|---|---|
| Limits | 25 MiB per object. 20 objects and 100 MiB of them per event |
| Retries | 3 attempts and 60 seconds per object, and 60 seconds for all the objects of one event. Bytes the project already has are not sent again |
| When something is not uploaded | The event is always sent. A string stays in the event, as it did before there were uploads; bytes and files are left out; a cut input or output keeps its start. The event's properties then hold `um.upload_failed`, a list such as `[{"name": "receipt.png", "reason": "failed"}]`. The reasons are `failed`, `too_large`, `too_many`, `redaction_on`, `unsupported` and `uploads_off`. A string that stays in the event is cut if the event would otherwise be over 1 MiB, and the properties then hold `um.truncated`. One line is logged per cause, not per event |
| A server without uploads | A server from before uploads answers `404`, `405` or `501`. The SDK asks once, then not again for 10 minutes; the reason is `unsupported` |
| After a failure | Once an object could not be uploaded, no upload is tried for 60 seconds, then for twice as long each time the first one after the pause fails too, up to 10 minutes; one upload that works makes it 60 seconds again. Until then strings stay in the event and bytes and files are left out, with the reason `failed`, so that a store that cannot be reached does not hold back your events |
| Order | An event is sent after its uploads. One slow upload delays the events queued behind it |
| Masking | `mask` is called with a string or bytes value before it is uploaded. A file's contents are not passed to it |
| Redaction | With `redact_pii`, text is redacted before it is uploaded; bytes and files are left out, with the reason `redaction_on`. A project with redaction on takes no uploads, and its text stays in the event, where the server redacts it: the SDK asks once, then not again for 10 minutes |
| Sampling | An event that is sampled out uploads nothing |
| Queue full | Bytes waiting to be uploaded count against `max_queue_bytes`. When it is full, the bytes of attachments are dropped first, before any event. A string stays with its event |
| `flush()` and `shutdown()` | `flush()` waits for uploads, within its timeout. In `shutdown()`, and with `immediate`, uploads get half of the time; the events then go without what is missing |
| `uploads=False` | Nothing is uploaded: a long string stays in the event, long text is cut (it ends in `…[truncated]`, and the event's properties hold `um.truncated`), and bytes and files are left out with the reason `uploads_off` |

## Indicators and users

### `um.track_indicator(event_id, name, **fields)`

Attaches feedback to an event.

| Argument | Meaning |
|---|---|
| `indicator_type` | `default`, `feedback`, `edit` or `standard`. Default `default` |
| `sentiment` | `POSITIVE`, `NEGATIVE` or `OTHER` |
| `comment` | The user's words, for feedback |
| `after` | The corrected text, for an edit |
| `properties` | A dict of anything else |

### `um.identify(user_id, traits)`

Records facts about a user. Traits merge with those already stored.

```python
import unfinished_machines as um

event_id = um.track_ai(user_id="user_123", event="support_agent", input="hi", output="hello")
um.track_indicator(event_id, "thumbs_down", indicator_type="feedback", sentiment="NEGATIVE",
                   comment="Did not answer the question")
um.identify("user_123", {"plan": "team", "company": "Acme"})
um.flush()
```

## Delivery

The SDK queues what you record and sends it from a background thread.

| Behaviour | Detail |
|---|---|
| When it sends | `begin` and `finish` at once; everything else within `upload_interval` (1 second) |
| Retries | Up to 3 attempts per send, on network errors, `408`, `425`, `429` and `5xx`. A `Retry-After` header is honoured, up to 30 seconds, and pauses every request |
| Server unreachable | Network errors, timeouts, `408`, `425`, `429`, `502`, `503` and `504`: items stay queued and are tried again, with a wait that doubles up to 30 seconds. Each wait is shortened by a random amount, up to half, so that many clients do not all try at once. An item still undelivered after `max_retry_age` (5 minutes) is dropped and counted |
| Server error on a batch | `500` and other `5xx`: the batch is tried again for 3 rounds. Then it is sent in halves, so one bad item cannot hold back the others. An item that still fails alone is kept until `max_retry_age`, then dropped and counted. It does not hold up what comes after it |
| A bad item | `400` or `422`: the batch is sent again in halves at once. The item the server will not read is dropped and counted |
| Too large | On `413` the batch is split the same way. A single item the server will not take is dropped and counted |
| Refusals | `401`, `403`, `404`, `405` and any redirect (`3xx`) are not retried or split. The batch is logged and counted as dropped. After 3 refusals in a row, one error says that nothing will be delivered until the write key or endpoint is fixed; later refusals are logged at debug level |
| Redirects | Never followed, so the key and the content go only to `endpoint`. The log line names the status and the host it pointed to |
| Retrying is safe | The server merges by event ID, so a request sent twice does not make a duplicate |
| Request size | A request holds at most `upload_size` items and 4 MiB of JSON. Bodies over 1 KB are sent gzip-compressed |
| Queue full | Past `max_queue_size` items or `max_queue_bytes`, the oldest items are dropped and counted. One line is logged, at most every 10 seconds |
| Values JSON cannot hold | `NaN` and infinity are sent as `null`; half of a surrogate pair is sent as `?` |
| Exit | A normal interpreter exit flushes, within `flush_timeout` |
| Forks | A forked child starts with an empty queue and its own sender. What the parent had queued is sent by the parent only |
| Spans | Spans go on the same queue as events, in requests of up to 100, and follow the same rules |

### `um.flush(timeout=None)` and `um.shutdown(timeout=None)`

`flush` sends everything queued, events and spans, and returns a `FlushResult`. It returns within its timeout even when the background sender is stuck in a request; what that sender holds is counted as pending. `shutdown` flushes and then stops the client; anything still unsent is dropped, or kept in `UM_FAILED_DIR` if it is set. A call made after `shutdown` does not wait on the network: what it records is sent by a short-lived thread, or when the interpreter exits. Spans that end after `shutdown` are not sent.

```python
import unfinished_machines as um

um.track_ai(user_id="user_123", event="support_agent", input="hi", output="hello")
result = um.flush()
print(bool(result), result.delivered, result.pending, result.dropped, result.timed_out)
```

| Field | Meaning |
|---|---|
| `delivered` | True if everything queued before the call was accepted by the server. The result itself is truthy in that case |
| `pending` | Items still queued or being sent |
| `dropped` | Items lost since the last flush: refused by the server, too old, or dropped from a full queue |
| `timed_out` | The timeout ran out |

### Spans during an outage

Spans and events share one queue and one set of rules. In an outage, spans are kept for `max_retry_age`, like events, and count toward `max_queue_size` and `max_queue_bytes`. They are sent as OTLP/JSON, gzip-compressed over 1 KB. `OTEL_EXPORTER_OTLP_*` and `OTEL_BSP_*` settings do not apply to them.

### Where the key may go

The endpoint must be `https://`. Plain `http://` is allowed only for a local host: `localhost`, a loopback or private address (`127.0.0.0/8`, `::1`, `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `169.254.0.0/16`, `fc00::/7`), a name with no dot (such as a container called `server`), or a name ending `.local` or `.internal`. With any other `http://` endpoint, the SDK logs one error and sends nothing. It does not raise.

If your data plane sits behind a dotted internal name over plain `http://`, such as `http://um.corp.example:8080/v1`, set `UM_ALLOW_HTTP=1` (or `allow_http=True`). Do this only on a network you trust: the write key is then sent in the clear.

Upload addresses from the server follow the same rule. An upload address that breaks it is not used, and the event is sent without that object.

Every other request in the package that carries a key or token follows it too, and none follows a redirect:

| Where | With an address that breaks the rule | On a redirect |
|---|---|---|
| `Reader` | Raises `ValueError` when it is made, as for a missing key. It also takes `allow_http=True` | Raises `ReadError` with the code `redirect` |
| `check`, `simulate` commands | Print why and exit 2. The key is never printed | Print why and exit 2 |
| `resend` command | Prints why and exits 2 | Counts as a refusal: the file is kept, and it exits 1 |
| `Simulation.tool` (simulated tools) | The request gets no simulated tools: `can_simulate_tools` is false | Not matched, with the reason |

### Keeping what is given up on

Set `UM_FAILED_DIR=/path` (or `failed_dir=`) to keep what the SDK gives up on: items too old to retry, refused, dropped from a full queue, or left at shutdown. Each request body is written to its own file, as it would have been sent, after the mask and redaction. The write key is never written.

With `UM_FAILED_DIR` set, your users' content is at rest on that machine's disk. The files are readable by their owner only (`0600`), and the directory is made `0700` if the SDK creates it. The directory is capped at `UM_FAILED_DIR_MAX_MB` (100 MB by default); past the cap the oldest files are deleted to make room, with one warning.

Send the files again once the problem is fixed:

```bash
python -m unfinished_machines resend /path
```

It uses `UM_WRITE_KEY` and `UM_ENDPOINT` (or `--write-key` and `--endpoint`) and the same rules as the client. A file is deleted once the server takes it, and kept otherwise. It stops at the first sign that the server is down or refuses the key. It reads the files every Unfinished Machines SDK writes. It exits 0 when every file was sent, 1 when some are kept, and 2 on an error.

## Serverless and signals

On AWS Lambda, Vercel, Cloud Functions, Cloud Run and Azure Functions the process is frozen once the request ends. The SDK detects these from the environment and sends each item as soon as it is queued. Set `immediate=True` to get this anywhere, or `immediate=False` to turn it off.

Sending is still done by a background thread, so call `um.flush()` before the handler returns:

```python
import unfinished_machines as um

def handler(event, context):
    um.track_ai(user_id="user_123", event="support_agent", input="hi", output="hello")
    um.flush(timeout=2.0)
    return {"statusCode": 200}
```

On `SIGTERM` the SDK flushes for at most 5 seconds. Then it calls the handler your program had installed, or, if there was none, lets the process die of the signal as before. It does this only when the client is made on the main thread and `SIGTERM` is not ignored. A handler you install later replaces it: call `um.flush()` from that handler. `SIGKILL` cannot be caught. Turn this off with `handle_sigterm=False`.

## Masking

`mask` is called with each piece of content before it is queued: the input, the output, each tool call's input, output and error, each attachment's value, each property value, and the input and output of spans made with `tool` and `task`. What it returns is sent.

```python
import unfinished_machines as um

def mask(value):
    return value.replace("4111 1111 1111 1111", "[card]") if isinstance(value, str) else value

client = um.Client(mask=mask)
```

Spans are masked too, whoever made them, including spans from model-client instrumentation: `mask` is called with each string in the span's name, attribute values, event names and attributes, link attributes, status message and the resource. It is not called with the IDs that link a span to its event, or with the model name.

If `mask` raises, that field is left out and an error is logged. If it raises on a span's name, the span is dropped and counted.

## Sampling

`sample_rate=0.25` sends a quarter of events. The choice is made from the event ID, so an event is kept or left out as a whole: its patches, its indicators, the spans of its `tool` and `task` calls and the model calls made in it go together, and every SDK makes the same choice for the same ID. `identify` is always sent. Spans from a framework's instrumentation are not sampled.

## Errors and logging

No call raises into your code. Problems are logged under the logger name `unfinished_machines`:

```python
import logging

logging.getLogger("unfinished_machines").setLevel(logging.DEBUG)
```

The write key is never logged.

## Documentation

The full documentation is at https://unfinishedmachines.com/docs/ ; this page is [https://unfinishedmachines.com/docs/sdk/python](https://unfinishedmachines.com/docs/sdk/python).

## This repository

This repository is exported, at each release, from the repository the SDK is developed in, so
its history is one commit per release. Issues are welcome here. A pull request is read, and
if it is taken, the change is made where the SDK is developed and arrives here with the next
release.

## Licence

MIT: see [LICENSE](LICENSE).
