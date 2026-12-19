"""Small shared helpers: JSONL / JSON / YAML IO, hashing, time, .env loading, a tiny schema validator."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

import yaml


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def sha256_file(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def stable_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def stable_hash(obj) -> str:
    return sha256_text(stable_json(obj))


def read_jsonl(p: Path) -> Iterator[dict]:
    p = Path(p)
    if not p.exists():
        return
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(p: Path, rows: Iterable[dict]) -> int:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, p)
    return n


def append_jsonl(p: Path, rows: Iterable[dict]) -> int:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(p, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def write_json(p: Path, obj) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def read_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def read_yaml(p: Path) -> dict:
    return yaml.safe_load(Path(p).read_text(encoding="utf-8")) or {}


def write_yaml(p: Path, obj: dict, header: str = "") -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(obj, sort_keys=False, allow_unicode=True, width=120)
    p.write_text((header + "\n" if header else "") + text, encoding="utf-8")


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_dotenv(root: Path, name: str = ".env") -> list:
    """Load ``KEY=VALUE`` lines of a git-ignored ``.env`` into ``os.environ`` (values already set win).

    No dependency, values are never logged. Returns the keys that were set."""
    p = Path(root) / name
    if not p.is_file():
        return []
    set_keys = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if not k:
            continue
        if k in os.environ and k.endswith("_API_KEY") and not looks_like_key(os.environ[k]) and looks_like_key(v):
            import sys

            print(f"warning: {k} in the environment is malformed (non-ASCII or whitespace); using the value from {name}",
                  file=sys.stderr)
            os.environ[k] = v
            set_keys.append(k)
        elif k not in os.environ:
            os.environ[k] = v
            set_keys.append(k)
    return set_keys


def looks_like_key(v: str) -> bool:
    """A plausible API key: non-empty printable ASCII without whitespace. Never logs the value."""
    return bool(v) and v.isascii() and v.isprintable() and not any(c.isspace() for c in v)


def validate_schema(obj, schema, path: str = "$") -> list:
    """Tiny structural validator (no dependency). ``schema`` is a nested spec::

        {"type": "object", "required": [...], "properties": {k: spec}, "extra": True|False}
        {"type": "array", "items": spec, "min": n, "max": n}
        {"type": "string" | "boolean" | "number" | "integer" | "null" | "any", "enum": [...]}
        {"anyOf": [spec, ...]}

    Returns a list of "path: message" strings (empty = valid)."""
    errs = []
    if "anyOf" in schema:
        sub = [validate_schema(obj, s, path) for s in schema["anyOf"]]
        if all(sub):
            errs.append(f"{path}: matches none of {len(sub)} alternatives ({'; '.join(sub[0])})")
        return errs
    t = schema.get("type", "any")
    types = {"object": dict, "array": list, "string": str, "boolean": bool, "number": (int, float), "integer": int,
             "null": type(None)}
    if t != "any":
        ok = isinstance(obj, types[t]) and not (t in ("number", "integer") and isinstance(obj, bool))
        if not ok:
            errs.append(f"{path}: expected {t}, got {type(obj).__name__}")
            return errs
    if "enum" in schema and obj not in schema["enum"]:
        errs.append(f"{path}: {obj!r} not in {schema['enum']}")
    if t == "object":
        for k in schema.get("required", []):
            if k not in obj:
                errs.append(f"{path}.{k}: missing")
        for k, sub in (schema.get("properties") or {}).items():
            if k in obj:
                errs.extend(validate_schema(obj[k], sub, f"{path}.{k}"))
        if schema.get("extra") is False:
            for k in obj:
                if k not in (schema.get("properties") or {}):
                    errs.append(f"{path}.{k}: unexpected key")
    if t == "array":
        if "min" in schema and len(obj) < schema["min"]:
            errs.append(f"{path}: at least {schema['min']} items")
        if "max" in schema and len(obj) > schema["max"]:
            errs.append(f"{path}: at most {schema['max']} items")
        if "items" in schema:
            for i, x in enumerate(obj):
                errs.extend(validate_schema(x, schema["items"], f"{path}[{i}]"))
    return errs


def parse_json_text(text: str):
    """Parse model output as JSON: strips ``` fences and leading/trailing prose around the outermost {...} / [...]."""
    s = (text or "").strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else ""
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    s = s.strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (s.find("{"), s.find("[")) if i >= 0]
    if not starts:
        raise json.JSONDecodeError("no JSON object found", s, 0)
    a = min(starts)
    b = max(s.rfind("}"), s.rfind("]"))
    return json.loads(s[a:b + 1])
