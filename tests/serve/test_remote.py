"""RemoteEngine and the async app path (Plan 7 Task 2)."""

import asyncio
import json
import time

import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
from pydantic import TypeAdapter  # noqa: E402

from yev.serve.app import create_app  # noqa: E402
from yev.serve.backends import EngineError  # noqa: E402
from yev.serve.contract import QuestionSpec  # noqa: E402
from yev.serve.mapping import Unsupported  # noqa: E402
from yev.serve.remote import RemoteEngine  # noqa: E402
from yev.train import readout  # noqa: E402

QS = TypeAdapter(dict[str, QuestionSpec])
CHOICE = {"type": "choice", "instructions": "Which colour?", "criteria": {"red": "warm", "blue": None, "green": "grass"}}
NOUL = {"type": "noul", "instructions": "Is it spam?", "criteria": {"true": "ads", "false": None}}


class StubBackend:
    """Scores letter i as -i (so A wins), after an optional delay; records calls and peak concurrency."""

    def __init__(self, delay=0.0, fail=None):
        self.delay, self.fail, self.calls, self.inflight, self.peak = delay, fail, [], 0, 0

    async def letter_logprobs(self, prompts, letters):
        self.calls.append((prompts, letters))
        self.inflight += 1
        self.peak = max(self.peak, self.inflight)
        try:
            await asyncio.sleep(self.delay)
            if self.fail:
                raise EngineError(self.fail)
            return [[-float(i) for i in range(len(ls))] for ls in letters]
        finally:
            self.inflight -= 1


def remote(tok, backend, **kw):
    return RemoteEngine(tok, backend, None, **kw)


def test_remote_answer_uses_backend_scores(tok):
    b = StubBackend()
    e = remote(tok, b)
    answers, usage = asyncio.run(e.answer_async("a state", QS.validate_python({"c": CHOICE, "n": NOUL})))
    assert answers["c"].choice == "red"
    expect = readout.probs([0.0, -1.0, -2.0], 3)
    assert answers["c"].probabilities["red"] == pytest.approx(expect[0])
    assert answers["n"].noul == pytest.approx(readout.probs([0.0, -1.0], 2)[0])
    prompts, letters = b.calls[0]
    assert len(prompts) == 2 and [len(x) for x in letters] == [3, 2]
    assert letters[0] == [tok.encode(L)[0] for L in "ABC"]
    assert usage["output_tokens"] == 0 and usage["input_tokens"] == sum(len(p) for p in prompts)


def test_remote_too_long_is_422_without_engine_call(tok):
    b = StubBackend()
    e = remote(tok, b, max_len=5)
    with pytest.raises(Unsupported, match="longer than the maximum model length"):
        asyncio.run(e.answer_async("a state " * 20, QS.validate_python({"c": CHOICE})))
    assert b.calls == []


def test_remote_chat_probs(tok):
    e = remote(tok, StubBackend())
    user = json.dumps({"state": "s", "question": "q?",
                       "options": [{"label": "A", "key": "x"}, {"label": "B", "key": "y"}]})
    p = asyncio.run(e.chat_probs_async([{"role": "user", "content": user}]))
    assert set(p) == {"A", "B"} and p["A"] > p["B"]


def _client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


def test_engine_error_is_503(tok):
    app = create_app(remote(tok, StubBackend(fail="vllm engine at http://x: ConnectError: refused")))

    async def go():
        async with _client(app) as c:
            return await c.post("/v1/systemone", json={"state": "s", "questions": {"c": CHOICE}})

    r = asyncio.run(go())
    assert r.status_code == 503
    assert r.json()["error"]["type"] == "engine_unavailable" and "refused" in r.json()["error"]["message"]


def test_remote_requests_overlap(tok):
    b = StubBackend(delay=0.3)
    app = create_app(remote(tok, b))

    async def go():
        async with _client(app) as c:
            t = time.perf_counter()
            rs = await asyncio.gather(*(c.post("/v1/systemone", json={"state": f"s{i}", "questions": {"c": CHOICE}})
                                        for i in range(8)))
            return rs, time.perf_counter() - t

    rs, dt = asyncio.run(go())
    assert all(r.status_code == 200 for r in rs)
    assert b.peak == 8 and dt < 1.5


class SlowTok:
    """The fake tokenizer, but each chat-template call holds the thread for a while (like Jinja on an 8k state)."""

    def __init__(self, tok, delay):
        self.tok, self.delay = tok, delay

    def encode(self, *a, **k):
        return self.tok.encode(*a, **k)

    def apply_chat_template(self, *a, **k):
        time.sleep(self.delay)
        return self.tok.apply_chat_template(*a, **k)


def test_tokenization_does_not_block_the_event_loop(tok):
    app = create_app(remote(SlowTok(tok, 0.25), StubBackend()))

    async def go():
        async with _client(app) as c:
            t = time.perf_counter()
            rs = await asyncio.gather(*(c.post("/v1/systemone", json={"state": f"s{i}", "questions": {"c": CHOICE}})
                                        for i in range(6)))
            return rs, time.perf_counter() - t

    rs, dt = asyncio.run(go())
    assert all(r.status_code == 200 for r in rs)
    assert dt < 1.0  # serialised on the loop this is >= 6 x 0.25 s


def test_remote_chat_completions_endpoint(tok):
    app = create_app(remote(tok, StubBackend()))
    user = json.dumps({"state": "s", "question": "q?",
                       "options": [{"label": "B", "key": "x"}, {"label": "A", "key": "y"}]})

    async def go():
        async with _client(app) as c:
            return await c.post("/v1/chat/completions", json={"model": "m", "logprobs": True,
                                                              "messages": [{"role": "user", "content": user}]})

    r = asyncio.run(go())
    assert r.status_code == 200
    body = r.json()
    assert body["choices"][0]["message"]["content"] == "B"  # first label scores highest in the stub
    assert {t["token"] for t in body["choices"][0]["logprobs"]["content"][0]["top_logprobs"]} == {"A", "B"}


def test_a_gone_caller_cancels_its_engine_work(tok):
    b = StubBackend(delay=30)
    app = create_app(remote(tok, b))
    body = json.dumps({"state": "s", "questions": {"c": CHOICE}}).encode()
    messages = [{"type": "http.request", "body": body, "more_body": False}, {"type": "http.disconnect"}]
    sent = []

    async def receive():
        return messages.pop(0) if len(messages) > 1 else messages[0]

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
             "path": "/v1/systemone", "raw_path": b"/v1/systemone", "query_string": b"", "root_path": "",
             "headers": [(b"content-type", b"application/json")], "client": ("t", 1), "server": ("t", 80)}

    async def go():
        t = time.perf_counter()
        await app(scope, receive, send)
        await asyncio.sleep(0)  # let the cancelled work unwind
        return time.perf_counter() - t

    dt = asyncio.run(go())
    assert sent[0]["status"] == 499
    assert dt < 5 and len(b.calls) == 1 and b.inflight == 0


def test_a_cancelled_handler_cancels_its_engine_work(tok):
    b = StubBackend(delay=30)
    app = create_app(remote(tok, b))

    async def go():
        async with _client(app) as c:
            call = asyncio.ensure_future(c.post("/v1/systemone", json={"state": "s", "questions": {"c": CHOICE}}))
            while not b.inflight:
                await asyncio.sleep(0.01)
            call.cancel()  # as a server does to a handler that outlives its shutdown timeout
            await asyncio.gather(call, return_exceptions=True)
            await asyncio.sleep(0)
            return b.inflight

    assert asyncio.run(asyncio.wait_for(go(), 10)) == 0
