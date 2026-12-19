"""Model gateway and providers: cache key, budget, spending cap, OpenAI request body. httpx.post is monkeypatched;
no network."""
import hashlib
import json

import pytest
from PIL import Image

from capqa.gateway import (PROVIDERS, ModelGateway, NotRunnable, ProviderError, cache_key, call_cost,
                           estimate_input_tokens)
from capqa.util import stable_hash


class _Resp:
    def __init__(self, status, body):
        self.status_code, self._body, self.text = status, body, json.dumps(body)

    def json(self):
        return self._body


def _ok(text="{}"):
    return {"id": "req-1", "model": "m", "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1200, "completion_tokens": 50, "total_tokens": 1250,
                      "prompt_tokens_details": {"image_tokens": 1100, "text_tokens": 100}}}


@pytest.fixture
def openai_on(monkeypatch):
    import httpx

    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    sent = []
    monkeypatch.setattr(httpx, "post", lambda url, json=None, **k: sent.append((url, json)) or _Resp(200, _ok()))
    return sent


def test_cache_key_ignores_image_paths_only(tmp_path):
    a = {"content": [{"type": "text", "text": "rules"}, {"type": "image", "path": "/a/x.jpg", "sha256": "s1", "role": "A"}],
         "params": {"effort": "low"}}
    b = {**a, "content": [a["content"][0], {**a["content"][1], "path": "/elsewhere/y.jpg"}]}
    assert cache_key("p", "m", "v", "q", a) == cache_key("p", "m", "v", "q", b)
    c = {**a, "content": [a["content"][0], {**a["content"][1], "sha256": "s2"}]}
    assert cache_key("p", "m", "v", "q", a) != cache_key("p", "m", "v", "q", c)
    assert cache_key("p", "m", "v", "q", a) != cache_key("p", "m", "v2", "q", a)
    text_only = {"content": [{"type": "text", "text": "rules"}], "params": {}}     # text-only keys: the plain hash
    assert cache_key("p", "m", "v", "q", text_only) == stable_hash(
        {"provider": "p", "model": "m", "pv": "v", "prompt": "q", "inputs": text_only})


def test_availability(monkeypatch):
    p = PROVIDERS["openai"]
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert p.available({"allow_paid_api": False})[0] is False
    assert "OPENAI_API_KEY" in p.available({"allow_paid_api": True})[1]
    monkeypatch.setenv("OPENAI_API_KEY", "bad key")
    assert "malformed" in p.available({"allow_paid_api": True})[1]
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    assert p.available({"allow_paid_api": True}) == (True, "")
    gw = ModelGateway.__new__(ModelGateway)
    gw.cfg, gw.max_cost, gw.pricing, gw.cache_only = {"allow_paid_api": True}, 1.0, {}, False
    with pytest.raises(NotRunnable, match="no entry for 'gpt'"):
        gw.preflight({("openai", "gpt")})
    with pytest.raises(NotRunnable, match="unknown model provider"):
        gw.preflight({("nope", "m")})


def test_cache_ledger_and_cost_budget(tmp_path, openai_on):
    pr = {"gpt": {"input_per_mtok": 1.0, "output_per_mtok": 10.0, "currency": "USD"}}
    ledger = tmp_path / "ledger.jsonl"
    g = ModelGateway(tmp_path / "c.sqlite", {"allow_paid_api": True, "max_cost": 0.003, "pricing": pr}, ledger, "t")
    ask = lambda text: g.call("openai", "gpt", "v1", text, {"content": [], "params": {}})
    r = ask("a")
    assert r["call"]["cached"] is False and r["call"]["cost"] == pytest.approx(0.0017)
    assert ask("a")["call"]["cached"] is True and len(openai_on) == 1        # a cached call is not sent
    ask("b")
    with pytest.raises(NotRunnable, match="cost budget exhausted"):
        ask("c")
    rows = [json.loads(x) for x in ledger.read_text().splitlines()]
    assert len(rows) == 2 and rows[0]["tag"] == "t" and rows[0]["api_key_id"] == hashlib.sha256(b"x").hexdigest()[:8]
    assert g.stats()["live_calls"] == 2 and g.stats()["cached_calls"] == 1


def test_retry_then_error(tmp_path, monkeypatch):
    import httpx

    monkeypatch.setenv("OPENAI_API_KEY", "x")
    seq = iter([_Resp(503, {}), _Resp(200, _ok("{\"a\": 1}"))])
    monkeypatch.setattr(httpx, "post", lambda *a, **k: next(seq))
    p = PROVIDERS["openai"]
    monkeypatch.setattr(p, "sleep", lambda s: None)
    out = p.complete("gpt", "q", {"content": [], "params": {}})
    assert out["text"] == "{\"a\": 1}" and out["attempts"] == 2
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _Resp(400, {"error": "bad"}))
    with pytest.raises(ProviderError, match="HTTP 400"):
        p.complete("gpt", "q", {"content": [], "params": {}})


def test_call_cap_file_binds_every_gateway(tmp_path, openai_on, monkeypatch):
    """call_cap.json next to the ledger: a cap on live calls counted in the ledger, so it holds across runs and
    processes. Cached and fake calls are free."""
    import httpx

    ledger, cap = tmp_path / "ledger.jsonl", tmp_path / "call_cap.json"
    cfg = {"allow_paid_api": True, "max_calls": 1000}

    def ask(g, text):
        return g.call("openai", "gpt", "v1", "P", {"content": [{"type": "text", "text": text}], "params": {}})

    assert ModelGateway(tmp_path / "f.sqlite", cfg, ledger).call_cap is None   # no file, no cap
    cap.write_text(json.dumps({"key": "night", "max_calls": 2}))
    g = ModelGateway(tmp_path / "c.sqlite", cfg, ledger, "t1")
    ask(g, "a")
    assert ask(g, "a")["call"]["cached"] is True                           # a cached call takes no place
    g2 = ModelGateway(tmp_path / "c.sqlite", cfg, ledger, "t2")              # another run, same ledger
    ask(g2, "b")
    with pytest.raises(NotRunnable, match="call cap night exhausted"):
        ask(g2, "c")
    assert g2.stats()["call_cap_used"] == 2 and g2.inflight == 0
    assert g2.call("fake", "m", "pv", "P", {})["text"].startswith("fake:")   # the fake provider is not capped
    assert [json.loads(x)["call_cap_key"] for x in ledger.read_text().splitlines()] == ["night", "night", None]

    monkeypatch.setattr(httpx, "post", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
    cap.write_text(json.dumps({"key": "other", "max_calls": 1}))
    g3 = ModelGateway(tmp_path / "c.sqlite", cfg, ledger, "t3")
    with pytest.raises(Exception):
        ask(g3, "d")
    assert g3.inflight == 0 and g3.cap_calls_used() == 0                     # a failed call frees its place

    cap.write_text(json.dumps({"key": "x"}))
    with pytest.raises(NotRunnable, match="call_cap.json"):
        ModelGateway(tmp_path / "e.sqlite", cfg, ledger)


def test_call_cap_file_cost_limit(tmp_path, openai_on):
    """call_cap.json with max_cost: the cost is computed from the token usage in the ledger at the cap's own prices, so
    a run config without pricing is capped all the same; a call whose worst case would pass the limit is refused
    before it is made."""
    ledger, cap = tmp_path / "ledger.jsonl", tmp_path / "call_cap.json"
    price = {"gpt": {"input_per_mtok": 3.0, "output_per_mtok": 12.0, "currency": "USD"}}
    per_call = 1200 / 1e6 * 3.0 + 50 / 1e6 * 12.0                              # 0.0042
    cfg = {"allow_paid_api": True}                                             # no pricing in the run config

    def ask(g, text, model="gpt"):
        return g.call("openai", model, "v1", "P", {"content": [{"type": "text", "text": text}], "params": {"max_tokens": 100}})

    cap.write_text(json.dumps({"key": "night", "max_cost": 0.009, "pricing": price}))
    g = ModelGateway(tmp_path / "c.sqlite", cfg, ledger, "t1")
    ask(g, "a")
    ask(g, "b")
    assert g.cap_used() == (2, pytest.approx(2 * per_call)) and g.cap_reserved == 0.0
    g2 = ModelGateway(tmp_path / "c.sqlite", cfg, ledger, "t2")                # 0.0084 spent + worst case > 0.009
    with pytest.raises(NotRunnable, match="call cap night exhausted: spent 0.0084"):
        ask(g2, "c")
    with pytest.raises(NotRunnable, match="no price for 'other'"):
        ask(g2, "d", "other")
    assert ask(g2, "a")["call"]["cached"] is True and g2.stats()["call_cap_cost"] == pytest.approx(2 * per_call)

    cap.write_text(json.dumps({"key": "night", "max_cost": 1}))                # a cost limit needs prices
    with pytest.raises(NotRunnable, match="max_cost without pricing"):
        ModelGateway(tmp_path / "e.sqlite", cfg, ledger)


def test_cache_only_never_calls_a_provider(tmp_path, openai_on, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    g = ModelGateway(tmp_path / "c.sqlite", {}, tmp_path / "ledger.jsonl", cache_only=True)
    g.preflight({("openai", "gpt")})                                           # no key needed
    with pytest.raises(NotRunnable, match="cache only"):
        g.call("openai", "gpt", "v1", "q", {"content": [], "params": {}})
    assert openai_on == [] and not (tmp_path / "ledger.jsonl").exists()


def test_estimate_input_tokens(tmp_path):
    p = tmp_path / "a.png"
    Image.new("RGB", (750, 100)).save(p)
    n = estimate_input_tokens("x" * 300, {"content": [{"type": "image", "path": str(p)}, {"type": "text", "text": "y" * 30}]})
    assert n == 300 // 3 + 50 + (100 + 85) + (10 + 10)


def test_openai_prompt_cache_usage_cost_and_key():
    """cached_tokens / cache_write_tokens are recorded and priced at their own rates when the pricing names them (else
    at the input price); prompt_cache_key is sent only when configured."""
    p = PROVIDERS["openai"]
    out = p._parse({"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 2000, "completion_tokens": 100, "total_tokens": 2100,
                              "prompt_tokens_details": {"cached_tokens": 1536}}}, 1)
    assert out["usage"]["cached_tokens"] == 1536 and out["usage"]["cache_write_tokens"] is None
    pr = {"m": {"input_per_mtok": 1.0, "cached_input_per_mtok": 0.05, "cache_write_per_mtok": 1.25, "output_per_mtok": 5.0}}
    assert call_cost(pr, "m", out["usage"]) == round((464 * 1.0 + 1536 * 0.05 + 100 * 5.0) / 1e6, 6)
    assert call_cost(pr, "m", {"prompt_tokens": 2000, "completion_tokens": 0, "cache_write_tokens": 2000}) == 0.0025
    plain = {"m": {"input_per_mtok": 1.0, "output_per_mtok": 5.0}}
    assert call_cost(plain, "m", out["usage"]) == round((2000 * 1.0 + 100 * 5.0) / 1e6, 6)   # no cached price
    assert call_cost({}, "m", out["usage"]) is None                                          # never invented
    inputs = {"content": [{"type": "text", "text": "x"}], "params": {"max_tokens": 10}}
    assert "prompt_cache_key" not in p.build_body("gpt", "q", inputs)
    body = p.build_body("gpt", "q", {**inputs, "params": {"max_tokens": 10, "prompt_cache_key": "capqa-1",
                                                          "enable_thinking": False, "effort": "low"}})
    assert body["prompt_cache_key"] == "capqa-1" and body["max_completion_tokens"] == 10 and "max_tokens" not in body
    assert body["reasoning_effort"] == "low" and "enable_thinking" not in body


def test_openai_prompt_cache_split():
    """prompt_cache: split puts the final text block in a message of its own; split_explicit marks the breakpoint."""
    p = PROVIDERS["openai"]
    inputs = {"content": [{"type": "text", "text": "rules"}, {"type": "text", "text": "Image 1"}], "params": {}}
    assert len(p.build_body("gpt", "q", inputs)["messages"]) == 1
    m = p.build_body("gpt", "q", {**inputs, "params": {"prompt_cache": "split"}})["messages"]
    assert [len(x["content"]) for x in m] == [2, 1] and m[1]["content"][0]["text"] == "q"
    assert "prompt_cache_breakpoint" not in m[0]["content"][-1]
    m = p.build_body("gpt", "q", {**inputs, "params": {"prompt_cache": "split_explicit"}})["messages"]
    assert m[0]["content"][-1]["prompt_cache_breakpoint"] == {"mode": "explicit"} and "prompt_cache_breakpoint" not in m[0]["content"][0]


def test_openai_responses_api_body_and_parse(tmp_path):
    """api: responses sends the same request to /responses (input items, breakpoint kept, images inline) and maps its
    usage."""
    p = PROVIDERS["openai"]
    img = tmp_path / "a.jpg"
    Image.new("RGB", (4, 4)).save(img)
    inputs = {"content": [{"type": "text", "text": "rules"}, {"type": "image", "path": str(img), "sha256": "s"}],
              "params": {"max_tokens": 50, "effort": "medium", "response_format": "json_object", "prompt_cache": "split_explicit",
                         "prompt_cache_key": "k", "api": "responses"}}
    b = p.responses_body("gpt", "q", inputs)
    assert b["input"][0]["content"][0] == {"type": "input_text", "text": "rules"}
    assert b["input"][0]["content"][1]["type"] == "input_image"
    assert b["input"][0]["content"][1]["image_url"].startswith("data:image/jpeg;base64,")
    assert b["input"][0]["content"][1]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert b["input"][1]["content"] == [{"type": "input_text", "text": "q"}] and b["max_output_tokens"] == 50
    assert b["reasoning"] == {"effort": "medium"} and b["text"] == {"format": {"type": "json_object"}} and b["prompt_cache_key"] == "k"
    assert b["store"] is False
    out = p._parse_responses({"status": "completed", "output": [{"type": "reasoning"}, {"type": "message", "content": [
        {"type": "output_text", "text": "{}"}]}], "usage": {"input_tokens": 2000, "output_tokens": 30, "total_tokens": 2030,
        "input_tokens_details": {"cached_tokens": 1536, "cache_write_tokens": 0}}}, 1)
    assert out["text"] == "{}" and out["usage"]["prompt_tokens"] == 2000 and out["usage"]["cached_tokens"] == 1536
    assert out["usage"]["cache_write_tokens"] == 0 and out["finish_reason"] == "stop" and out["raw_usage"]["input_tokens"] == 2000


def test_openai_cache_breakpoint_markers():
    """Request blocks marked cache_breakpoint get an explicit breakpoint too (split_explicit only)."""
    p = PROVIDERS["openai"]
    inputs = {"content": [{"type": "text", "text": "rules", "cache_breakpoint": True}, {"type": "text", "text": "a"},
                          {"type": "text", "text": "b", "cache_breakpoint": True}], "params": {"prompt_cache": "split_explicit"}}
    m = p.build_body("gpt", "q", inputs)["messages"]
    assert [("prompt_cache_breakpoint" in b) for b in m[0]["content"]] == [True, False, True] and len(m[1]["content"]) == 1
    plain = p.build_body("gpt", "q", {**inputs, "params": {}})["messages"]
    assert len(plain) == 1 and not any("prompt_cache_breakpoint" in b for b in plain[0]["content"])


def test_responses_request_goes_to_the_responses_url(tmp_path, openai_on, monkeypatch):
    monkeypatch.setattr(PROVIDERS["openai"], "_parse_responses", lambda j, a: {"text": "{}", "usage": {}})
    PROVIDERS["openai"].complete("gpt", "q", {"content": [], "params": {"api": "responses"}})
    PROVIDERS["openai"].complete("gpt", "q", {"content": [], "params": {}})
    assert [u for u, _ in openai_on] == ["https://api.openai.com/v1/responses", "https://api.openai.com/v1/chat/completions"]


# ---- the OpenAI provider's live path, httpx.post faked: no network, no real sleep

@pytest.fixture
def live(monkeypatch):
    """OpenAI provider with a key, httpx.post answering from a script of responses (or exceptions), sleeps recorded."""
    import httpx

    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    p = PROVIDERS["openai"]
    st = {"script": [], "posts": [], "sleeps": []}

    def post(url, json=None, headers=None, timeout=None, **k):
        st["posts"].append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        nxt = st["script"].pop(0) if len(st["script"]) > 1 else st["script"][0]
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(p, "sleep", st["sleeps"].append)
    return p, st


def _chat_ok():
    return {"id": "chatcmpl-1", "model": "gpt", "choices": [{"message": {"content": "{\"questions\": []}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3000, "completion_tokens": 400, "total_tokens": 3400,
                      "prompt_tokens_details": {"cached_tokens": 2048, "image_tokens": 900, "text_tokens": 2100},
                      "completion_tokens_details": {"reasoning_tokens": 320}}}


def _responses_ok(status="completed"):
    return {"id": "resp-1", "model": "gpt", "status": status, "created_at": 1,
            "output": [{"type": "reasoning", "summary": []},
                       {"type": "message", "content": [{"type": "output_text", "text": "{\"questions\""},
                                                       {"type": "refusal", "refusal": "no"},
                                                       {"type": "output_text", "text": ": []}"}]}],
            "usage": {"input_tokens": 5000, "output_tokens": 700, "total_tokens": 5700,
                      "input_tokens_details": {"cached_tokens": 4096},
                      "output_tokens_details": {"reasoning_tokens": 600}}}


def test_openai_live_chat_call_parses_text_and_usage(live):
    p, st = live
    st["script"] = [_Resp(200, _chat_ok())]
    out = p.complete("gpt", "q", {"content": [{"type": "text", "text": "rules"}], "params": {"max_tokens": 900}})
    assert out["text"] == "{\"questions\": []}" and out["attempts"] == 1 and out["finish_reason"] == "stop"
    assert out["request_id"] == "chatcmpl-1" and out["raw"]["model"] == "gpt" and out["timing"]["transport"] == "inline"
    assert out["usage"] == {"prompt_tokens": 3000, "completion_tokens": 400, "total_tokens": 3400, "image_tokens": 900,
                            "text_tokens": 2100, "reasoning_tokens": 320, "cached_tokens": 2048, "cache_write_tokens": None}
    (sent,) = st["posts"]
    assert sent["url"] == "https://api.openai.com/v1/chat/completions"
    assert sent["headers"]["Authorization"] == "Bearer x" and sent["json"]["max_completion_tokens"] == 900
    assert [b["text"] for b in sent["json"]["messages"][0]["content"]] == ["rules", "q"]
    assert sent["timeout"].read == p.TIMEOUT and sent["timeout"].connect == 20.0 and st["sleeps"] == []


def test_openai_live_responses_call_parses_text_and_usage(live, monkeypatch):
    p, st = live
    monkeypatch.setenv("OPENAI_BASE_URL", "https://relay.example/v1/")         # a relay; the trailing slash is dropped
    st["script"] = [_Resp(200, _responses_ok())]
    out = p.complete("gpt", "q", {"content": [], "params": {"api": "responses", "max_tokens": 900}})
    assert out["text"] == "{\"questions\": []}"                                 # output_text parts joined, refusal skipped
    assert out["usage"] == {"prompt_tokens": 5000, "completion_tokens": 700, "total_tokens": 5700, "reasoning_tokens": 600,
                            "cached_tokens": 4096, "cache_write_tokens": None}
    assert out["finish_reason"] == "stop" and out["request_id"] == "resp-1" and out["attempts"] == 1
    assert st["posts"][0]["url"] == "https://relay.example/v1/responses" and st["posts"][0]["json"]["max_output_tokens"] == 900
    st["script"] = [_Resp(200, _responses_ok("incomplete"))]
    assert p.complete("gpt", "q", {"content": [], "params": {"api": "responses"}})["finish_reason"] == "incomplete"


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_openai_live_retries_then_succeeds(live, status):
    p, st = live
    st["script"] = [_Resp(status, {"error": "busy"}), _Resp(status, {"error": "busy"}), _Resp(200, _chat_ok())]
    out = p.complete("gpt", "q", {"content": [], "params": {}})
    assert out["attempts"] == 3 and len(st["posts"]) == 3 and out["usage"]["cached_tokens"] == 2048
    assert len(st["sleeps"]) == 2 and 2 <= st["sleeps"][0] < 3 and 4 <= st["sleeps"][1] < 5     # 2**attempt + jitter


def test_openai_live_gives_up_after_max_attempts(live):
    p, st = live
    st["script"] = [_Resp(503, {"error": "overloaded"})]
    with pytest.raises(ProviderError, match=r"gave up after 5 attempts; last error HTTP 503: .*overloaded"):
        p.complete("gpt", "q", {"content": [], "params": {}})
    assert len(st["posts"]) == p.MAX_ATTEMPTS == 5 and len(st["sleeps"]) == 4      # no sleep after the last attempt
    assert [int(s) for s in st["sleeps"]] == [2, 4, 8, 16]


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_openai_live_client_error_is_not_retried(live, status):
    p, st = live
    st["script"] = [_Resp(status, {"error": {"message": "bad request body"}}), _Resp(200, _chat_ok())]
    with pytest.raises(ProviderError, match=f"openai gpt: HTTP {status}: .*bad request body"):
        p.complete("gpt", "q", {"content": [], "params": {}})
    assert len(st["posts"]) == 1 and st["sleeps"] == []


def test_openai_live_timeout_and_transport_error(live):
    import httpx

    p, st = live
    st["script"] = [httpx.ReadTimeout("read timed out"), httpx.ConnectError("refused"), _Resp(200, _chat_ok())]
    out = p.complete("gpt", "q", {"content": [], "params": {"api": None}})
    assert out["attempts"] == 3 and len(st["sleeps"]) == 2
    st["posts"].clear()
    st["sleeps"].clear()
    st["script"] = [httpx.ReadTimeout("read timed out")]
    with pytest.raises(ProviderError, match="openai gpt \\(responses\\): gave up after 5 attempts; last error ReadTimeout: read timed out"):
        p.complete("gpt", "q", {"content": [], "params": {"api": "responses"}})
    assert len(st["posts"]) == 5 and len(st["sleeps"]) == 4


def test_live_call_ledger_row_and_cost(tmp_path, live):
    """A live call through the gateway: the ledger row (usage incl. cached and reasoning tokens, cost at the pricing
    with its cached-input price, attempts, finish reason, timing, key fingerprint, never a key), the gateway's totals,
    the cache; a cached replay costs the same and writes no row."""
    p, st = live
    st["script"] = [_Resp(429, {}), _Resp(200, _chat_ok())]
    pr = {"gpt": {"input_per_mtok": 2.0, "cached_input_per_mtok": 0.5, "output_per_mtok": 10.0, "currency": "USD"}}
    ledger = tmp_path / "ledger.jsonl"
    g = ModelGateway(tmp_path / "c.sqlite", {"allow_paid_api": True, "pricing": pr}, ledger, "run:x")
    inputs = {"content": [{"type": "text", "text": "rules"}], "params": {"max_tokens": 900}}
    r = g.call("openai", "gpt", "v1", "q", inputs)
    want = round((3000 - 2048) / 1e6 * 2.0 + 2048 / 1e6 * 0.5 + 400 / 1e6 * 10.0, 6)          # 0.006928
    assert want == 0.006928 and r["call"]["cost"] == want and r["call"]["cached"] is False
    (row,) = [json.loads(x) for x in ledger.read_text().splitlines()]
    assert row["tag"] == "run:x" and row["provider"] == "openai" and row["model"] == "gpt" and row["prompt_version"] == "v1"
    assert row["cache_key"] == cache_key("openai", "gpt", "v1", "q", inputs) == r["call"]["cache_key"]
    assert row["usage"]["cached_tokens"] == 2048 and row["usage"]["reasoning_tokens"] == 320 and row["usage"]["prompt_tokens"] == 3000
    assert row["cost"] == want and row["currency"] == "USD" and row["attempts"] == 2 and row["finish_reason"] == "stop"
    assert row["timing"]["transport"] == "inline" and row["call_cap_key"] is None
    assert row["api_key_id"] == hashlib.sha256(b"x").hexdigest()[:8] and "Bearer" not in ledger.read_text()
    assert g.spent == want and g.usage_total == {"prompt_tokens": 3000, "completion_tokens": 400}
    again = g.call("openai", "gpt", "v1", "q", inputs)
    assert again["call"]["cached"] is True and again["call"]["cost"] == want and again["text"] == r["text"]
    assert len(st["posts"]) == 2 and len(ledger.read_text().splitlines()) == 1 and g.spent == want


def test_failed_live_call_writes_no_ledger_row_and_is_not_cached(tmp_path, live):
    p, st = live
    st["script"] = [_Resp(401, {"error": "no"})]
    ledger = tmp_path / "ledger.jsonl"
    g = ModelGateway(tmp_path / "c.sqlite", {"allow_paid_api": True}, ledger)
    with pytest.raises(ProviderError, match="HTTP 401"):
        g.call("openai", "gpt", "v1", "q", {"content": [], "params": {}})
    assert not ledger.exists() and g.spent == 0.0 and g.cached_calls == 0
    st["script"] = [_Resp(200, _chat_ok())]
    assert g.call("openai", "gpt", "v1", "q", {"content": [], "params": {}})["call"]["cached"] is False   # not cached
    assert len(ledger.read_text().splitlines()) == 1
