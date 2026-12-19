"""Model providers behind the gateway: OpenAI (chat completions or the Responses API) and an offline fake one.

A provider has ``available(cfg) -> (ok, why)`` and ``complete(model, prompt, inputs) -> {text, usage, ...}``.
``inputs = {"content": [blocks], "params": {...}}``: the blocks are sent in order, each ``{"type": "text", "text"}`` or
``{"type": "image", "path", "sha256"}`` (images read from ``path``, sent inline as base64), and ``prompt`` follows as
the last text block.
"""
from __future__ import annotations

import base64
import os
import random
import time
from pathlib import Path

from ..util import looks_like_key, stable_hash


class ProviderError(RuntimeError):
    """A non-retryable provider failure (bad request, auth, unknown model, exhausted retries)."""


class Provider:
    name = ""

    def available(self, cfg: dict) -> tuple:
        return False, "not implemented"

    def complete(self, model: str, prompt: str, inputs: dict) -> dict:
        raise NotImplementedError


class FakeProvider(Provider):
    """Deterministic, offline: echoes a hash. For tests only."""
    name = "fake"

    def available(self, cfg):
        return True, ""

    def complete(self, model, prompt, inputs):
        return {"text": "fake:" + stable_hash({"m": model, "p": prompt, "i": inputs})[:12], "usage": {}}


class OpenAIProvider(Provider):
    """OpenAI. Images inline as base64. ``max_tokens`` is sent as ``max_completion_tokens`` (it then also bounds
    reasoning tokens) and ``effort`` as ``reasoning_effort``; a parameter the run config does not set is not sent, so a
    model that refuses ``temperature`` or ``seed`` is configured by leaving them out. ``prompt_cache: split`` sends the
    final text block (the per-image text) as a message of its own so that the blocks before it are a reusable prefix
    (``split_explicit`` also marks an explicit cache breakpoint there, and on every request block marked
    ``cache_breakpoint: true``). ``prompt_cache_key`` (role config) is sent as is; OpenAI caches a prompt's prefix of
    1024+ tokens by itself, and the usage reports ``cached_tokens``. ``api: responses`` (role config) sends the same
    request to the Responses API instead of chat completions. Key: ``OPENAI_API_KEY``; ``OPENAI_BASE_URL`` for a relay."""
    name = "openai"
    KEY_ENV = "OPENAI_API_KEY"
    BASE_ENV = "OPENAI_BASE_URL"
    DEFAULT_BASE = "https://api.openai.com/v1"
    RETRY_STATUS = (429, 500, 502, 503, 504)
    MAX_ATTEMPTS = 5
    TIMEOUT = 600.0

    def __init__(self):
        self.sleep = time.sleep   # patched in tests

    def base_url(self) -> str:
        return (os.environ.get(self.BASE_ENV) or self.DEFAULT_BASE).rstrip("/")

    def available(self, cfg):
        if not cfg.get("allow_paid_api"):
            return False, "models.allow_paid_api is false in the run config"
        if not os.environ.get(self.KEY_ENV):
            return False, f"{self.KEY_ENV} is not set (export it or put it in a git-ignored .env)"
        if not looks_like_key(os.environ[self.KEY_ENV]):
            return False, f"{self.KEY_ENV} is malformed (non-ASCII or whitespace); `unset {self.KEY_ENV}` and use .env"
        try:
            import httpx  # noqa: F401
        except ImportError:
            return False, "the 'httpx' package is not installed"
        return True, ""

    @staticmethod
    def _image_block(im: dict) -> dict:
        p = Path(im["path"])
        mime = im.get("mime") or ("image/png" if p.suffix.lower() == ".png" else "image/jpeg")   # from the file suffix
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}

    def build_body(self, model: str, prompt: str, inputs: dict) -> dict:
        """The chat-completions body: ``inputs["content"]`` blocks in order, ``prompt`` as the final text block."""
        params = dict(inputs.get("params") or {})
        content = []
        for b in inputs.get("content") or []:
            content.append(self._image_block(b) if b.get("type") == "image" else {"type": "text", "text": b["text"]})
        content.append({"type": "text", "text": prompt})
        body = {"model": model, "messages": [{"role": "user", "content": content}], "stream": False}
        for k in ("temperature", "top_p", "seed", "max_tokens"):
            if params.get(k) is not None:
                body[k] = params[k]
        if params.get("response_format") == "json_object":
            body["response_format"] = {"type": "json_object"}
        if "max_tokens" in body:
            body["max_completion_tokens"] = body.pop("max_tokens")
        effort = params.get("effort")
        if effort is not None:
            body["reasoning_effort"] = effort
        key = params.get("prompt_cache_key")
        if key:                       # prompt caching: requests sharing a prefix are routed to the same cache
            body["prompt_cache_key"] = str(key)
        mode = params.get("prompt_cache")
        content = body["messages"][0]["content"]
        if mode == "split_explicit":  # more breakpoints: request blocks marked cache_breakpoint (same index in content)
            for i, blk in enumerate(inputs.get("content") or []):
                if blk.get("cache_breakpoint") and i < len(content) - 1:
                    content[i] = {**content[i], "prompt_cache_breakpoint": {"mode": "explicit"}}
        if mode in ("split", "split_explicit") and len(content) > 1:
            # The cache breakpoint is at the end of the last message, so the varying final text block goes into a
            # message of its own: everything before it (instructions, images) is a prefix the next call can reuse.
            stable = [dict(b) for b in content[:-1]]
            if mode == "split_explicit":
                stable[-1]["prompt_cache_breakpoint"] = {"mode": "explicit"}
            body["messages"] = [{"role": "user", "content": stable}, {"role": "user", "content": content[-1:]}]
        return body

    def responses_body(self, model: str, prompt: str, inputs: dict) -> dict:
        """The same request for the Responses API: the chat body's messages as ``input`` items (input_text /
        input_image, cache breakpoints kept), max_output_tokens, reasoning.effort, JSON format, prompt_cache_key;
        nothing is stored on the provider's side."""
        chat = self.build_body(model, prompt, inputs)

        def item(b):
            out = ({"type": "input_text", "text": b["text"]} if b["type"] == "text"
                   else {"type": "input_image", "image_url": b["image_url"]["url"]})
            if "prompt_cache_breakpoint" in b:
                out["prompt_cache_breakpoint"] = b["prompt_cache_breakpoint"]
            return out

        body = {"model": model, "store": False,
                "input": [{"role": m["role"], "content": [item(b) for b in m["content"]]} for m in chat["messages"]]}
        if "max_completion_tokens" in chat:
            body["max_output_tokens"] = chat["max_completion_tokens"]
        if "reasoning_effort" in chat:
            body["reasoning"] = {"effort": chat["reasoning_effort"]}
        if chat.get("response_format") == {"type": "json_object"}:
            body["text"] = {"format": {"type": "json_object"}}
        for k in ("prompt_cache_key", "temperature", "top_p"):
            if k in chat:
                body[k] = chat[k]
        return body

    @staticmethod
    def _parse(j: dict, attempt: int) -> dict:
        ch = (j.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        u = j.get("usage") or {}
        pd = u.get("prompt_tokens_details") or u.get("input_tokens_details") or {}
        cd = u.get("completion_tokens_details") or {}
        usage = {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                 "total_tokens": u.get("total_tokens"), "image_tokens": pd.get("image_tokens"),
                 "text_tokens": pd.get("text_tokens"), "reasoning_tokens": cd.get("reasoning_tokens"),
                 # prompt caching: input tokens read from / written to the provider's cache, part of prompt_tokens
                 "cached_tokens": pd.get("cached_tokens"), "cache_write_tokens": pd.get("cache_write_tokens")}
        return {"text": msg.get("content") or "", "usage": usage, "raw_usage": u, "request_id": j.get("id"),
                "finish_reason": ch.get("finish_reason"), "attempts": attempt,
                "raw": {k: j.get(k) for k in ("id", "model", "created", "system_fingerprint")},
                "reasoning_content": msg.get("reasoning_content")}

    @staticmethod
    def _parse_responses(j: dict, attempt: int) -> dict:
        u = j.get("usage") or {}
        idt, odt = u.get("input_tokens_details") or {}, u.get("output_tokens_details") or {}
        text = "".join(c.get("text") or "" for o in j.get("output") or [] if o.get("type") == "message"
                       for c in o.get("content") or [] if c.get("type") == "output_text")
        usage = {"prompt_tokens": u.get("input_tokens"), "completion_tokens": u.get("output_tokens"),
                 "total_tokens": u.get("total_tokens"), "reasoning_tokens": odt.get("reasoning_tokens"),
                 "cached_tokens": idt.get("cached_tokens"), "cache_write_tokens": idt.get("cache_write_tokens")}
        return {"text": text, "usage": usage, "raw_usage": u, "request_id": j.get("id"),
                "finish_reason": j.get("status") if j.get("status") != "completed" else "stop", "attempts": attempt,
                "raw": {k: j.get(k) for k in ("id", "model", "created_at", "incomplete_details")}}

    def complete(self, model, prompt, inputs):
        import httpx

        responses = (inputs.get("params") or {}).get("api") == "responses"
        headers = {"Authorization": f"Bearer {os.environ[self.KEY_ENV]}", "Content-Type": "application/json"}
        t0 = time.time()
        if responses:
            body, url, parse = self.responses_body(model, prompt, inputs), self.base_url() + "/responses", self._parse_responses
        else:
            body, url, parse = self.build_body(model, prompt, inputs), self.base_url() + "/chat/completions", self._parse
        what = f"{self.name} {model}" + (" (responses)" if responses else "")
        last = None
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                r = httpx.post(url, json=body, headers=headers, timeout=httpx.Timeout(self.TIMEOUT, connect=20.0))
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last = f"{type(e).__name__}: {e}"
            else:
                if r.status_code == 200:
                    out = parse(r.json(), attempt)
                    out["timing"] = {"transport": "inline", "upload_s": 0.0, "total_s": round(time.time() - t0, 2)}
                    return out
                last = f"HTTP {r.status_code}: {r.text[:500]}"
                if r.status_code not in self.RETRY_STATUS:
                    raise ProviderError(f"{what}: {last}")
            if attempt < self.MAX_ATTEMPTS:
                self.sleep(min(60.0, (2 ** attempt) + random.uniform(0, 1)))
        raise ProviderError(f"{what}: gave up after {self.MAX_ATTEMPTS} attempts; last error {last}")


PROVIDERS = {p.name: p for p in (FakeProvider(), OpenAIProvider())}
KEY_ENV = {"openai": "OPENAI_API_KEY"}
