"""Prompts, model roles and the JSON call with one re-ask.

- ``load_prompt``: a prompt id ``name.vN`` is the file ``prompts/name_vN.md``. The id goes into the model-cache key.
- ``Role``: one model configuration (provider, model, sampling parameters) from the run config.
- ``call_json``: one JSON-returning call; on unparseable or schema-invalid output it asks once more with the error
  appended (a changed prompt, so the response cache cannot replay the bad answer).
- ``CallLog``: per-image guard against issuing the exact same request twice, plus the per-call rows of the trace.
- ``RunContext``: what a pipeline step needs from the run (its id, seed, config, gateway, project root).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .gateway import NotRunnable
from .util import parse_json_text, stable_hash, validate_schema

PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"


def prompt_path(version: str) -> Path:
    """"capqa_direct_system.v19" -> prompts/capqa_direct_system_v19.md"""
    return PROMPT_DIR / (version.replace(".v", "_v") + ".md")


def load_prompt(version: str) -> str:
    return prompt_path(version).read_text(encoding="utf-8")


def fill(template: str, **values) -> str:
    """Replace ``{{NAME}}`` placeholders with string values. A placeholder left unfilled is an error (it would reach
    the model)."""
    missing = sorted(set(re.findall(r"\{\{([A-Z_]+)\}\}", template)) - set(values))
    if missing:
        raise ValueError(f"unfilled placeholder(s) in prompt: {missing}")
    return re.sub(r"\{\{([A-Z_]+)\}\}", lambda m: str(values[m.group(1)]), template)


def prompts_sha256(versions) -> dict:
    return {v: hashlib.sha256(load_prompt(v).encode()).hexdigest() for v in versions}


@dataclass
class RunContext:
    run_id: str
    seed: int
    params: dict
    models: Optional[object] = None          # capqa.gateway.ModelGateway
    root: Optional[object] = None            # pathlib.Path of the project root

    def model(self, provider: str, model: str, prompt_version: str, prompt: str, inputs: dict) -> dict:
        if self.models is None:
            raise NotRunnable("this run has no model gateway")
        return self.models.call(provider, model, prompt_version, prompt, inputs)


class Role:
    """A model role: provider + model + sampling parameters. Only the parameters in KEYS (plus ``enable_thinking``
    and ``response_format``) reach the request and the cache key."""

    KEYS = ("temperature", "seed", "max_tokens", "effort", "top_p", "prompt_cache_key", "prompt_cache", "api")

    def __init__(self, name: str, cfg: dict):
        self.name = name
        self.cfg = dict(cfg or {})
        if not self.cfg.get("provider") or not self.cfg.get("model"):
            raise ValueError(f"role {name!r} needs a provider and a model; got {self.cfg}")
        self.provider = self.cfg["provider"]
        self.model = self.cfg["model"]

    def params(self) -> dict:
        p = {k: self.cfg[k] for k in self.KEYS if self.cfg.get(k) is not None}
        p["enable_thinking"] = bool(self.cfg.get("enable_thinking", False))   # part of the cache key; never sent to OpenAI
        if self.cfg.get("response_format") == "json_object":
            p["response_format"] = "json_object"
        return p

    def pair(self) -> tuple:
        return (self.provider, self.model)


class DuplicateRequest(RuntimeError):
    """The exact same request was about to be issued twice for one image (a retry that changes nothing)."""


class CallLog:
    def __init__(self):
        self.seen = set()
        self.rows = []

    def check(self, role: Role, prompt_version: str, prompt: str, inputs: dict, allow_repeat: bool = False):
        k = stable_hash({"p": role.pair(), "pv": prompt_version, "prompt": prompt, "inputs": inputs})
        if k in self.seen and not allow_repeat:
            raise DuplicateRequest(f"{prompt_version}: identical request issued twice for one image")
        self.seen.add(k)


def call_json(ctx, role: Role, prompt_version: str, prompt: str, content: list, schema: dict, log: CallLog,
              step: str) -> tuple:
    """-> (parsed dict | None, error str | None, calls [gateway call records]).

    ``content``: ordered request blocks (text / image) sent before ``prompt``. One extra re-ask on invalid output."""
    inputs = {"content": content, "params": role.params()}
    calls, err, text = [], None, ""
    for attempt in range(2):
        p = prompt if attempt == 0 else prompt + f"\n\nYour previous output was invalid ({err}). Return corrected JSON only."
        log.check(role, prompt_version, p, inputs)
        resp = ctx.model(role.provider, role.model, prompt_version, p, inputs)
        call = {**resp["call"], "role": role.name, "step": step, "attempt": attempt + 1,
                "finish_reason": resp.get("finish_reason")}
        calls.append(call)
        text = resp.get("text") or ""
        log.rows.append({"step": step, "role": role.name, "prompt_version": prompt_version, "attempt": attempt + 1,
                         "cached": resp["call"].get("cached"), "usage": resp.get("usage"),
                         "prompt_tail": p[-1500:], "raw_response": text[:6000]})
        try:
            obj = parse_json_text(text)
        except ValueError as e:
            err = f"not JSON: {e}"
            continue
        errs = validate_schema(obj, schema)
        if errs:
            err = "; ".join(errs[:6])
            continue
        return obj, None, calls
    return None, f"{err}; last output: {text[:300]}", calls
