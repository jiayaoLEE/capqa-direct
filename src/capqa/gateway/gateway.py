"""Model gateway: every model call goes through ``ModelGateway.call``.

- Cache: every response is stored in SQLite under a key that hashes the provider, model, prompt version, prompt and
  inputs (``cache_key``). A request seen before is answered from the cache and costs nothing. Image blocks enter the
  key by their sha256 only, not by their file path, so a cache stays valid when the project folder moves.
- Budget per run (run config ``models``): ``max_calls`` caps live calls, ``max_cost`` caps the money spent in this
  process, computed from ``pricing`` (per model: input_per_mtok, cached_input_per_mtok, cache_write_per_mtok,
  output_per_mtok, currency). Without pricing no cost is invented (``cost`` is None) and ``max_cost`` cannot be used.
- Ledger: every live call is appended to ``data/model_ledger.jsonl`` (usage, cost, key fingerprint, never a key).
- Spending cap across runs and processes: ``call_cap.json`` next to the ledger (``load_call_cap``). Before a live call
  the gateway adds up the ledger rows tagged with the cap's key (cost from their token usage at the cap's own prices),
  the worst case of the calls in flight and the worst case of this call (estimated input + max_tokens of output), and
  refuses the call (NotRunnable) when the sum would pass ``max_cost`` (or when ``max_calls`` rows are reached). Cached
  calls and the fake provider are free.

A provider that is unavailable makes the run *not runnable* at preflight; nothing falls back to something else.
``cache_only`` (run flag ``--cache-only``): no provider is checked or called; a request that is not in the cache stops
the run (NotRunnable). Used to replay a finished run without an API key.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from pathlib import Path

from ..util import append_jsonl, now_iso, read_jsonl, stable_hash
from .providers import KEY_ENV, PROVIDERS

CALL_CAP_FILE = "call_cap.json"   # next to the model ledger


class NotRunnable(RuntimeError):
    """A run cannot (or can no longer) make model calls: missing key, unknown provider, budget or cap exhausted."""


def _key_inputs(inputs: dict) -> dict:
    """``inputs`` as they enter the cache key: image blocks without their local ``path`` (their ``sha256`` stays)."""
    if not isinstance(inputs, dict):
        return inputs
    out = dict(inputs)
    for k in ("content", "images"):
        if isinstance(inputs.get(k), list):
            out[k] = [{kk: vv for kk, vv in b.items() if kk != "path"} if isinstance(b, dict) and b.get("type", "image") == "image"
                      else b for b in inputs[k]]
    return out


def cache_key(provider: str, model: str, prompt_version: str, prompt: str, inputs: dict) -> str:
    return stable_hash({"provider": provider, "model": model, "pv": prompt_version, "prompt": prompt,
                        "inputs": _key_inputs(inputs)})


def estimate_input_tokens(prompt: str, inputs: dict) -> int:
    """Upper-bound estimate for budget reservation: each image ~ w*h/750 + 85 (capped at 1700), text ~ chars/3."""
    from PIL import Image

    n = len(prompt) // 3 + 50
    for b in inputs.get("content") or []:
        if b.get("type") == "image":
            try:
                with Image.open(b["path"]) as im:
                    w, h = im.size
                n += min(1700, int(w * h / 750) + 85)
            except OSError:
                n += 1700
        else:
            n += len(b.get("text") or "") // 3 + 10
    return n


def call_cost(pricing: dict, model: str, usage: dict):
    """-> cost in the pricing currency, or None when there is no pricing for the model (never invented).

    ``usage.cached_tokens`` / ``cache_write_tokens`` are part of the input tokens and are priced at
    ``cached_input_per_mtok`` / ``cache_write_per_mtok`` when the pricing names them, else at the input price."""
    pr = (pricing or {}).get(model)
    if not pr or not usage:
        return None
    pt = usage.get("prompt_tokens") if usage.get("prompt_tokens") is not None else usage.get("input_tokens")
    ct = usage.get("completion_tokens") if usage.get("completion_tokens") is not None else usage.get("output_tokens")
    if pt is None or ct is None:
        return None
    inp = float(pr.get("input_per_mtok", 0))
    cached, written = int(usage.get("cached_tokens") or 0), int(usage.get("cache_write_tokens") or 0)
    rest = max(0, pt - cached - written)
    return round(rest / 1e6 * inp + cached / 1e6 * float(pr.get("cached_input_per_mtok", inp))
                 + written / 1e6 * float(pr.get("cache_write_per_mtok", inp)) + ct / 1e6 * float(pr.get("output_per_mtok", 0)), 6)


def api_key_id(provider: str) -> str | None:
    """A short fingerprint of the API key a provider is using (first 8 hex digits of its SHA-256), for the ledger:
    it tells keys apart without storing any part of a key. None when the provider has no key set."""
    v = os.environ.get(KEY_ENV.get(provider, ""), "")
    return hashlib.sha256(v.encode("utf-8")).hexdigest()[:8] if v else None


def load_call_cap(ledger_path: Path | None) -> dict | None:
    """``call_cap.json`` next to the ledger -> the cap; no file -> None. A malformed file is an error, never "no cap".

        {"key": str, "max_calls": int, "max_cost": number, "pricing": {model: {input_per_mtok, output_per_mtok, currency}}}

    At least one of ``max_calls`` / ``max_cost``; ``max_cost`` needs ``pricing`` (the cap's own price list, so a run
    config cannot change it)."""
    path = Path(ledger_path).with_name(CALL_CAP_FILE) if ledger_path is not None else None
    if path is None or not path.exists():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        cap = {"key": str(doc["key"]), "file": str(path),
               "max_calls": int(doc["max_calls"]) if doc.get("max_calls") is not None else None,
               "max_cost": float(doc["max_cost"]) if doc.get("max_cost") is not None else None,
               "pricing": {str(m): {"input_per_mtok": float(pr["input_per_mtok"]), "output_per_mtok": float(pr["output_per_mtok"]),
                                    "currency": pr.get("currency")} for m, pr in (doc.get("pricing") or {}).items()}}
        if cap["max_calls"] is None and cap["max_cost"] is None:
            raise ValueError("neither max_calls nor max_cost")
        if cap["max_cost"] is not None and not cap["pricing"]:
            raise ValueError("max_cost without pricing")
        return cap
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise NotRunnable(f"{path} is not a valid cap ({e}); expected {{\"key\", \"max_calls\" and/or \"max_cost\" + \"pricing\"}}")


class ModelGateway:
    def __init__(self, cache_path: Path, cfg: dict, ledger_path: Path | None = None, tag: str = "",
                 cache_only: bool = False):
        self.cfg = dict(cfg or {})
        self.cache_only = cache_only
        self.max_calls = int(self.cfg.get("max_calls", 0) or 0)  # 0 = no limit on live calls
        self.max_cost = float(self.cfg.get("max_cost") or 0) or None
        self.pricing = dict(self.cfg.get("pricing") or {})
        self.call_cap = load_call_cap(ledger_path)
        self.inflight, self.cap_reserved = 0, 0.0
        self.ledger_path, self.tag = ledger_path, tag
        self.live_calls, self.cached_calls, self.spent = 0, 0, 0.0
        self.usage_total = {"prompt_tokens": 0, "completion_tokens": 0}
        self.lock = threading.RLock()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(cache_path), check_same_thread=False)
        self.db.execute("create table if not exists calls (key text primary key, provider text, model text, "
                        "prompt_version text, response text, created_at text)")

    def preflight(self, needed) -> None:
        if self.cache_only:
            return
        for provider, model in needed:
            p = PROVIDERS.get(provider)
            if p is None:
                raise NotRunnable(f"unknown model provider {provider!r}")
            ok, why = p.available(self.cfg)
            if not ok:
                raise NotRunnable(f"provider {provider} ({model}) unavailable: {why}")
            if self.max_cost and model not in self.pricing and provider != "fake":
                raise NotRunnable(f"a cost cap is set but models.pricing has no entry for {model!r}")

    def cap_used(self) -> tuple:
        """(live calls, their cost at the cap's prices) recorded in the ledger under the key of ``call_cap.json``
        (any run, any process). The cost is computed from the recorded token usage, not from the row's own ``cost``."""
        if not self.call_cap or self.ledger_path is None or not Path(self.ledger_path).exists():
            return 0, 0.0
        rows = [r for r in read_jsonl(self.ledger_path) if r.get("call_cap_key") == self.call_cap["key"]]
        return len(rows), round(sum(call_cost(self.call_cap["pricing"], r.get("model"), r.get("usage") or {}) or 0.0 for r in rows), 6)

    def cap_calls_used(self) -> int:
        return self.cap_used()[0]

    def cap_worst_case(self, model: str, prompt: str, inputs: dict) -> float:
        pr = self.call_cap["pricing"][model]
        n_out = int((inputs.get("params") or {}).get("max_tokens") or 8000)
        return estimate_input_tokens(prompt, inputs) / 1e6 * pr["input_per_mtok"] + n_out / 1e6 * pr["output_per_mtok"]

    def stats(self) -> dict:
        return {"live_calls": self.live_calls, "cached_calls": self.cached_calls, "spent": round(self.spent, 6),
                "max_calls": self.max_calls, "max_cost": self.max_cost, "usage_total": dict(self.usage_total),
                "call_cap": self.call_cap, "call_cap_used": self.cap_used()[0] if self.call_cap else None,
                "call_cap_cost": self.cap_used()[1] if self.call_cap else None}

    def call(self, provider, model, prompt_version, prompt, inputs) -> dict:
        key = cache_key(provider, model, prompt_version, prompt, inputs)
        rec = {"provider": provider, "model": model, "prompt_version": prompt_version, "cache_key": key}
        capped, cap_wc = 0, 0.0   # 1 and its reserved worst-case cost while this call holds a place under call_cap.json
        with self.lock:
            row = self.db.execute("select response from calls where key=?", (key,)).fetchone()
            if row:
                self.cached_calls += 1
            else:
                if self.cache_only:
                    raise NotRunnable(f"cache only: {provider} {model} ({prompt_version}) is not in the cache")
                if self.max_calls and self.live_calls >= self.max_calls:
                    raise NotRunnable(f"model call budget exhausted ({self.max_calls} live calls)")
                if self.max_cost and self.spent >= self.max_cost:
                    raise NotRunnable(f"model cost budget exhausted ({self.spent:.4f} >= {self.max_cost})")
                if self.call_cap and provider != "fake":
                    cc = self.call_cap
                    used, cost = self.cap_used()
                    if cc["max_calls"] is not None and used + self.inflight >= cc["max_calls"]:
                        raise NotRunnable(f"call cap {cc['key']} exhausted: {used} live calls recorded + "
                                          f"{self.inflight} in flight >= {cc['max_calls']} ({cc['file']})")
                    if cc["max_cost"] is not None:
                        if model not in cc["pricing"]:
                            raise NotRunnable(f"call cap {cc['key']} has a cost limit but no price for {model!r} ({cc['file']})")
                        cap_wc = self.cap_worst_case(model, prompt, inputs)
                        if cost + self.cap_reserved + cap_wc > cc["max_cost"]:
                            raise NotRunnable(f"call cap {cc['key']} exhausted: spent {cost:.4f} + in flight "
                                              f"{self.cap_reserved:.4f} + worst case of this call {cap_wc:.4f} > "
                                              f"{cc['max_cost']} ({cc['file']})")
                        self.cap_reserved += cap_wc
                    self.inflight += 1
                    capped = 1
                self.live_calls += 1   # reserved before the call so concurrent workers cannot overshoot
        if row:
            resp = json.loads(row[0])
            cost = call_cost(self.pricing, model, resp.get("usage") or {})
            return {**resp, "call": {**rec, "cached": True, "usage": resp.get("usage") or {}, "cost": cost}}
        try:
            resp = PROVIDERS[provider].complete(model, prompt, inputs)
        except BaseException:
            with self.lock:
                self.inflight -= capped   # a failed call writes no ledger row and frees its place
                self.cap_reserved = max(0.0, self.cap_reserved - cap_wc)
            raise
        usage = resp.get("usage") or {}
        cost = call_cost(self.pricing, model, usage)
        with self.lock:
            self.spent += cost or 0.0
            self.usage_total["prompt_tokens"] += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
            self.usage_total["completion_tokens"] += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
            self.db.execute("insert or replace into calls values (?,?,?,?,?,?)",
                            (key, provider, model, prompt_version, json.dumps(resp), now_iso()))
            self.db.commit()
            if self.ledger_path is not None:
                append_jsonl(self.ledger_path, [{"at": now_iso(), "tag": self.tag, **rec, "usage": usage, "cost": cost,
                                                 "currency": (self.pricing.get(model) or {}).get("currency"),
                                                 "attempts": resp.get("attempts"), "finish_reason": resp.get("finish_reason"),
                                                 "timing": resp.get("timing"),
                                                 "call_cap_key": self.call_cap["key"] if capped else None,
                                                 "api_key_id": api_key_id(provider)}])
            self.inflight -= capped   # the ledger row now holds this call's place
            self.cap_reserved = max(0.0, self.cap_reserved - cap_wc)
        return {**resp, "call": {**rec, "cached": False, "usage": usage, "cost": cost}}
