"""Static demo site of a direct-mode run: pictures, highlights, small charts, a few words. English, plain inline
JS/CSS, no external resource, no model call. Run from the project root:

    python scripts/build_demo_site.py --run capqa_direct_v19
    python scripts/build_demo_site.py --run capqa_direct_v19 --out data/demo/capqa_direct_demo_v19

Reads data/runs/<run>/traces/<image_key>.json (questions with status, data problems, inputs, cost of every call; equal to
direct_questions.jsonl / data_problems.jsonl) and run_manifest.json when present (bench set). Masks: scenes of the run's
bench set through capqa.tags.build(all_masks=True). Size grid: configs/bench/<bench>_sample.json (written by
scripts/sample_images.py); without it, objects of the scene and whitespace words of the caption, cut at the same edges.

Writes data/demo/capqa_direct_demo/ by default (wiped and rebuilt each time; --out to change):
    index.html   walk-through of one example image through the four steps (example data inline)
    stats.html   the run at a glance, inline SVG charts (line charts: 5 bins of about equal image count, ``equal_bins``)
    problems.html  one card per data-problem kind with up to 5 real examples (red outline on a crop, img/problems/)
    browse.html  grid of all images; per-image data loaded on demand from data/img/<key>.json
    assets/      site.css, viewer.js (shared stage + question viewer)
    img/         <key>.jpg (longest side <= 1000), <key>_t.jpg (320), marked images of the example only
Object areas travel as run-length label maps (one layer per set of non-overlapping objects) and are drawn in a canvas.
The example image is chosen by ``pick_example`` (rule printed at build time). System prompts are never written; the
build checks that no line of any prompts/capqa_direct*_system_*.md is in any output file, apart from the six key points.

Corrections mode (chosen when no trace has a data problem and the questions carry ``description``, as with system
prompt v19): every question is labelled "kept" or "corrected" (with a ``correction`` sentence) instead of a separate
list of data problems. The site then shows the six key points of KEY_POINTS_CORR, the corrected questions of the example
image in step 2, a kept / corrected chip on every question (the correction in the detail view), a kept-vs-corrected card
on stats.html, a C badge (corrected kept questions) in browse.html, and corrections.html instead of problems.html: up to
12 corrected questions with the question's objects highlighted (CORR_EXAMPLE_RULE, printed at build time). In both
modes an option shows its full words (its tags written as their words).
"""
from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "data/demo/capqa_direct_demo"
MARKER = ".direct_demo_site"
MAX_SIDE, THUMB = 1000, 320
TAG = re.compile(r"<([^<>]*?):([\d,\s]+)>")
KEY_POINTS = [  # six key points of the prompt (data-problems mode); nothing else of the prompt is shown
    ("eye", "Decide what is true from the image alone; the caption is only a hint."),
    ("flag", "First list what is wrong in the data: wrong masks, wrong caption statements, unrecognisable objects."),
    ("kinds", "Write three kinds of questions: object (with wrong options), multi-choice, and yes / no."),
    ("chain", "A multi-step question names only its starting object; each later object is written as “the one that …”."),
    ("target", "Every name must point to exactly one object in the image."),
    ("check", "Self-check at the end: drop any question the image does not clearly support."),
]
KEY_POINTS_CORR = [  # corrections mode (runs without data problems whose questions carry description / correction)
    ("eye", "Decide what is true from the image alone; the caption only suggests what to ask."),
    ("kinds", "Write three kinds of questions: object (with wrong options), multi-choice, and yes / no."),
    ("chain", "A multi-step question names only its starting object; each later object is written as “the one that …”."),
    ("num", "Every object is tagged with its number; a tag holds the head noun and the words before it."),
    ("flag", "Where the caption or the object list is clearly wrong, write what the image shows and label the question "
             "“corrected”, with the reason."),
    ("check", "Check every question against the rules, then rate confidence: high, medium or low."),
]
PROBLEM_LABEL = {"mask/area": "Mask area is off", "mask/link": "Mask is another thing", "mask": "Mask is off",
                 "caption/wrong": "Caption is wrong", "caption/unconfirmed": "Caption can't be confirmed",
                 "caption": "Caption problem", "unclear_object": "Object is unclear"}
REASON_LABEL = {"MULTI_OPTION_NAMED_IN_QUESTION": "An option is named in the question",
                "STEPS_NOT_CONNECTED": "Steps do not connect", "MULTI_NO_WRONG_OPTION": "No wrong option",
                "ANSWER_NAMED_IN_QUESTION": "Answer named in the question", "TAG_MALFORMED": "Broken number tag"}
# data-problem kinds the site leaves out; the run files keep them. Remove an entry to show that kind again everywhere
# (pages, counts, chips, badges, viewer).
HIDDEN_PROBLEMS = {("caption", "unconfirmed")}
FRAME_ASPECT = 0.6   # width / height of the example frame on problems.html (CSS aspect-ratio 3 / 5)
MASK_BINS, WORD_BINS = ("≤6", "7–12", ">12"), ("≤45", "46–70", ">70")
CELL_KEYS = [f"m{a} x w{b}" for a in ("<=6", "7-12", ">12") for b in ("<=45", "46-70", ">70")]


def real_path(p: str) -> Path:
    """A path written in a trace; when it no longer exists, the same data/... path under this project root."""
    if Path(p).exists():
        return Path(p)
    m = re.search(r"/(data/.*)$", p)
    return (ROOT / m.group(1)) if m else Path(p)


def object_list_text(user: str) -> str:
    """The object list exactly as the model saw it (lines after the header, up to the blank line)."""
    m = re.search(r"Object list \(number: the names the dataset gives it\):\n(.*?)(?:\n\n|$)", user, re.S)
    if not m:
        raise ValueError("object list not found in the user text")
    return m.group(1).rstrip()


def marked_images(images: list) -> tuple[Path | None, list[dict]]:
    """(original, [{"path", "shows"}]) from the flat caption/path list sent to the model."""
    original, marked = None, []
    for cap, path in zip(images[0::2], images[1::2]):
        if "The original image" in cap:
            original = real_path(path)
            continue
        m = re.search(r"objects shown:\s*([\d,\s]+)", cap)
        shows = [int(x) for x in re.findall(r"\d+", m.group(1))] if m else []
        marked.append({"path": real_path(path), "shows": shows})
    return original, marked


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def jdump(o) -> str:
    return json.dumps(o, ensure_ascii=False, separators=(",", ":"))


def reason_label(r: str) -> str:
    if r.startswith("DUPLICATE_OF:"):
        return "Duplicate of " + r.split(":", 1)[1]
    return REASON_LABEL.get(r, r.replace("_", " ").capitalize())


# ---------------------------------------------------------------- inputs

def bench_of(rd: Path, scene_ids: set, explicit: str | None) -> tuple[str, str]:
    if explicit:
        return explicit, "dev"
    man = rd / "run_manifest.json"
    if man.exists():
        c = json.loads(man.read_text())["config"]
        return c["bench_set"], c["set"]
    from capqa.scenes import load_scenes
    best = None
    for d in sorted((ROOT / "data/scenes").glob("*/dev/scenes.jsonl")):
        ids = {s["scene_id"] for s in load_scenes(d)}
        if scene_ids <= ids and (best is None or len(ids) < best[1]):
            best = (d.parent.parent.name, len(ids))
    if not best:
        sys.exit("no bench set holds all scenes of the run; pass --bench")
    return best[0], "dev"


def size_grid(bench: str, traces: dict, scenes: dict) -> tuple[dict, str]:
    for p in [ROOT / "configs/bench" / f"{bench}_sample.json"]:
        if p.exists():
            d = json.loads(p.read_text())
            if d.get("bench_set") == bench:
                rows = {r["image_id"]: r for r in d["images"]}
                if all(k in rows for k in traces):
                    return {k: {"n_masks": rows[k]["n_masks"], "n_words": rows[k]["n_words"], "cell": rows[k]["cell"]}
                            for k in traces}, str(p.relative_to(ROOT))
    out = {}
    for k, t in traces.items():
        nm = len(scenes[t["scene_id"]]["objects"])
        nw = len((t["inputs"].get("caption") or "").split())
        out[k] = {"n_masks": nm, "n_words": nw, "cell": cell_of(nm, nw)}
    return out, "computed from scenes (objects) and captions (whitespace words)"


def cell_of(nm: int, nw: int) -> str:
    a = "<=6" if nm <= 6 else ("7-12" if nm <= 12 else ">12")
    b = "<=45" if nw <= 45 else ("46-70" if nw <= 70 else ">70")
    return f"m{a} x w{b}"


def object_names(t: dict) -> dict:
    """number -> (names as in the model's object list, note in brackets)."""
    out = {}
    try:
        text = object_list_text(t["direct_call"]["user"])
    except Exception:
        text = ""
    for line in text.splitlines():
        m = re.match(r"\s*(\d+):\s*(.*?)\s*(?:\[(.*)\])?\s*$", line)
        if m:
            out[int(m.group(1))] = (m.group(2), m.group(3) or "")
    for o in t["inputs"]["objects"]:
        if o["id"] not in out:
            lab = re.sub(r"-(merged|other|stuff)", "", o.get("label") or "?").replace("-", " ")
            out[o["id"]] = (" / ".join(o["phrases"]) or lab, "" if o["phrases"] else "not in the caption")
    return out


def rle_layers(masks: dict, ids: list, shape) -> tuple[list, dict]:
    """Greedy layers of non-overlapping objects, each a run-length label map [v, n, v, n, ...] in row-major order."""
    layers, layer_of = [], {}
    for i in ids:
        m = masks[i]
        for li, L in enumerate(layers):
            if not (L[m] != 0).any():
                L[m] = i
                layer_of[i] = li
                break
        else:
            L = np.zeros(shape, dtype=np.uint16)
            L[m] = i
            layers.append(L)
            layer_of[i] = len(layers) - 1
    out = []
    for L in layers:
        f = L.ravel()
        cut = np.flatnonzero(np.diff(f)) + 1
        starts = np.concatenate([[0], cut])
        lens = np.diff(np.concatenate([starts, [f.size]]))
        out.append(np.stack([f[starts], lens], 1).ravel().astype(int).tolist())
    return out, layer_of


def anchor(m: np.ndarray) -> list:
    """Most interior point of the area (largest distance to its edge), for numbers and arrow ends."""
    from scipy.ndimage import distance_transform_edt
    if not m.any():
        return [0, 0]
    d = distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(d)), d.shape)
    return [int(x), int(y)]


def simplify_q(q: dict) -> dict:
    def opt(o):   # an option's full words: its text with every tag written as its words (else its phrase)
        words = TAG.sub(lambda m: m.group(1), o["text"]).strip() if o.get("text") else ""
        return {"p": words or o.get("phrase") or "", "ids": o.get("ids") or []}
    if q["kind"] == "yes_no":
        ans = q.get("answer")
    elif q["kind"] == "object":
        ans = opt(q["answer"]) if q.get("answer") else None
    else:
        ans = None
    g = q.get("guess")
    return {"id": q["id"], "kind": q["kind"], "forms": q.get("forms") or [], "n": q.get("n_steps") or 1,
            "steps": [{"f": s["from"], "t": s["to"], "r": s.get("relation") or ""} for s in q.get("steps") or []],
            "tq": q.get("tagged_question") or q.get("question") or "", "ans": ans,
            "cor": [opt(o) for o in q.get("correct_options") or []], "wro": [opt(o) for o in q.get("wrong_options") or []],
            "st": q.get("status") or "kept", "why": [reason_label(r) for r in q.get("reasons") or []],
            "guess": (g or {}).get("guess") if isinstance(g, dict) else None, "conf": q.get("confidence") or "",
            "desc": q.get("description") or "", "corr": q.get("correction") or ""}


def is_corrections_mode(traces: dict) -> bool:
    """Corrections mode: no trace has a data problem and some question carries ``description``."""
    return (not any(t.get("data_problems") for t in traces.values())
            and any(q.get("description") for t in traces.values() for q in t["direct_questions"]))


def status_group(st: str) -> str:
    return "kept" if st == "kept" else ("guessed" if st == "guessable" else "dropped")


def trace_cost(t: dict) -> tuple[float, float]:
    vis = sum(c.get("cost") or 0 for c in (t.get("direct_call") or {}).get("calls") or [])
    gue = sum(c.get("cost") or 0 for c in t.get("direct_guess_calls") or [])
    return vis, gue


# ---------------------------------------------------------------- example rule

def rule_text(corr: bool = False) -> str:
    return ("among images with one marked image and 6-14 listed objects (if none: all images), the one with the most "
            "of: a kept 3-step question, a kept 2-step question, a kept single-choice question, a kept multi-choice "
            "question, a kept yes, a kept no, "
            + ("a kept corrected question" if corr else "at least two kinds of data problem")
            + ", a question not kept; ties by image key")


RULE_TEXT = rule_text()


def features(rec: dict, corr: bool = False) -> dict:
    kept = [q for q in rec["questions"] if q["st"] == "kept"]
    return {"3-step": any(q["n"] == 3 for q in kept), "2-step": any(q["n"] == 2 for q in kept),
            "single-choice": any("single" in q["forms"] for q in kept), "multi-choice": any(q["kind"] == "multi" for q in kept),
            "yes": any(q["kind"] == "yes_no" and q["ans"] == "yes" for q in kept),
            "no": any(q["kind"] == "yes_no" and q["ans"] == "no" for q in kept),
            **({"corrected": any(q["desc"] == "corrected" for q in kept)} if corr else
               {"2+ problem kinds": len({p["k"] for p in rec["problems"]}) >= 2}),
            "not kept": any(q["st"] != "kept" for q in rec["questions"])}


def pick_example(recs: dict, corr: bool = False) -> tuple[str, dict, int]:
    pool = [k for k, r in recs.items() if len(r["marked_all"]) == 1 and 6 <= len(r["objects"]) <= 14] or list(recs)
    best = sorted(pool, key=lambda k: (-sum(features(recs[k], corr).values()), k))[0]
    return best, features(recs[best], corr), len(pool)


# ---------------------------------------------------------------- SVG charts (stats page)

C = {"q": "#2F6FDE", "a": "#E67814", "w": "#8C8C8C", "m": "#9646C8", "p": "#D62828", "ink": "#16232B", "mute": "#5B6870",
     "high": "#1E4FA8", "medium": "#4F86E3", "low": "#9DBCF0",
     "s1": "#9DBCF0", "s2": "#4F86E3", "s3": "#1E4FA8", "kept": "#2E7D5B", "dropped": "#B0B6B3", "guessed": "#E0A526",
     "corrected": "#C2571A"}


def svg_text(x, y, s, size=12, anchor="start", fill=None, weight=400) -> str:
    return (f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' text-anchor='{anchor}' fill='{fill or 'currentColor'}' "
            f"font-weight='{weight}'>{esc(s)}</text>")


def hstack(rows: list, segs: list, colors: list, width=400, bar=24, gap=16, label_w=92, legend=True) -> str:
    """rows: [(label, [v per seg])]; numbers printed on each segment and the total at the end."""
    tot_max = max([sum(v) for _, v in rows] + [1])
    W = width - label_w - 40
    top = 30 if legend else 12
    h = top + len(rows) * (bar + gap)
    out = [f"<svg viewBox='0 0 {width} {h}' class='ch'>"]
    if legend:
        x = label_w
        for s, c in zip(segs, colors):
            out.append(f"<rect x='{x}' y='4' width='11' height='11' rx='2' fill='{c}'/>" + svg_text(x + 15, 14, s, 11))
            x += 22 + 7 * len(s)
    for r, (lab, vals) in enumerate(rows):
        y = top + r * (bar + gap)
        out.append(svg_text(label_w - 8, y + bar * 0.68, lab, 12.5, "end", weight=600))
        x = label_w
        for v, c in zip(vals, colors):
            w = W * v / tot_max
            if v:
                out.append(f"<rect x='{x:.1f}' y='{y}' width='{w:.1f}' height='{bar}' fill='{c}'/>")
                if w > 18:
                    out.append(svg_text(x + w / 2, y + bar * 0.68, v, 12, "middle", "#fff", 600))
                else:
                    out.append(svg_text(x + w / 2, y - 2, v, 10.5, "middle", c, 700))
            x += w
        out.append(svg_text(x + 6, y + bar * 0.68, sum(vals), 12.5, weight=700))
    out.append("</svg>")
    return "".join(out)


def share_bar(parts: list, width=400, bar=30, fmt="{}") -> str:
    """parts: [(label, value, colour)] as one 100% bar; count and percent on wide parts and in a key row below."""
    tot = sum(v for _, v, _ in parts) or 1
    keys, x, row = [], 0, 0
    for lab, v, c in parts:
        t = f"{lab} {fmt.format(v)} · {100 * v / tot:.0f}%"
        w = 26 + 6.3 * len(t)
        if x and x + w > width:
            x, row = 0, row + 1
        keys.append((x, row, t, c))
        x += w
    out = [f"<svg viewBox='0 0 {width} {bar + 24 + 17 * row}' class='ch'>"]
    x = 0
    for lab, v, c in parts:
        w = width * v / tot
        if v:
            out.append(f"<rect x='{x:.1f}' y='0' width='{w:.1f}' height='{bar}' fill='{c}'/>")
            if w > 70:
                out.append(svg_text(x + w / 2, bar * 0.66, f"{fmt.format(v)} · {100 * v / tot:.0f}%", 12.5, "middle", "#fff", 700))
        x += w
    for x, row, t, c in keys:
        y = bar + 9 + 17 * row
        out.append(f"<rect x='{x}' y='{y}' width='10' height='10' rx='2' fill='{c}'/>" + svg_text(x + 14, y + 9, t, 11.5, weight=600))
    out.append("</svg>")
    return "".join(out)


def donut(parts: list, width=400, r=62, hole=36) -> str:
    """parts: [(label, value, colour)] as a ring; count and percent beside each part, the total in the middle."""
    import math
    tot = sum(v for _, v, _ in parts) or 1
    cx, cy = r + 6, r + 6
    out = [f"<svg viewBox='0 0 {width} {2 * r + 12}' class='ch'>"]
    a0 = -math.pi / 2
    for lab, v, c in parts:
        if not v:
            continue
        a1 = a0 + 2 * math.pi * v / tot
        big = 1 if a1 - a0 > math.pi else 0
        pt = lambda a, rr: (cx + rr * math.cos(a), cy + rr * math.sin(a))
        (x0, y0), (x1, y1), (x2, y2), (x3, y3) = pt(a0, r), pt(a1, r), pt(a1, hole), pt(a0, hole)
        d = (f"M{x0:.2f},{y0:.2f} A{r},{r} 0 {big} 1 {x1:.2f},{y1:.2f} L{x2:.2f},{y2:.2f} "
             f"A{hole},{hole} 0 {big} 0 {x3:.2f},{y3:.2f} Z") if v < tot else ""
        if d:
            out.append(f"<path d='{d}' fill='{c}' stroke='#fff' stroke-width='2'><title>{esc(lab)}: {v} ({100 * v / tot:.0f}%)</title></path>")
        else:
            out.append(f"<circle cx='{cx}' cy='{cy}' r='{(r + hole) / 2}' fill='none' stroke='{c}' stroke-width='{r - hole}'/>")
        a0 = a1
    out.append(svg_text(cx, cy + 2, tot, 17, "middle", weight=700) + svg_text(cx, cy + 16, "kept", 10.5, "middle", C["mute"]))
    for j, (lab, v, c) in enumerate([p for p in parts if p[1]]):
        y = cy - 22 + 26 * j
        out.append(f"<rect x='{2 * r + 34}' y='{y - 10}' width='12' height='12' rx='2' fill='{c}'/>"
                   + svg_text(2 * r + 52, y, f"{lab}", 13, weight=700)
                   + svg_text(2 * r + 112, y, f"{v} · {100 * v / tot:.0f}%", 13))
    out.append("</svg>")
    return "".join(out)


def tiles(items: list) -> str:
    return "<div class='tiles'>" + "".join(f"<div class='tile'><b>{esc(v)}</b><span>{esc(l)}</span></div>" for v, l in items) + "</div>"


def card(title: str, body: str, cls="") -> str:
    return f"<section class='card {cls}'><h3>{esc(title)}</h3>{body}</section>"


# ---------------------------------------------------------------- pages

def topbar(active: str, run: str, corr: bool = False) -> str:
    third = ("corrections", "corrections.html", "Corrections") if corr else ("problems", "problems.html", "Data problems")
    nav = "".join(f"<a href='{h}' class='{'on' if k == active else ''}'>{esc(t)}</a>"
                  for k, h, t in (("walk", "index.html", "Walk-through"), ("stats", "stats.html", "Run at a glance"),
                                  third, ("browse", "browse.html", "Browse")))
    leg = ("<span class='leg'><i style='--c:var(--q)'></i>question object<i style='--c:var(--a)'></i>answer"
           "<i style='--c:var(--w)'></i>wrong option<i style='--c:var(--m)'></i>“the one”"
           + ("" if corr else "<i style='--c:var(--p)'></i>data problem") + "</span>")
    return (f"<header class='top'><b class='brand'>capqa <span>direct engine</span></b><nav>{nav}</nav>{leg}"
            f"<span class='run'>{esc(run)}</span></header>")


def page(title: str, active: str, run: str, body: str, scripts: str = "", corr: bool = False) -> str:
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{esc(title)}</title><link rel='stylesheet' href='assets/site.css'></head><body class='{active}'>"
            f"{topbar(active, run, corr)}<main>{body}</main>{scripts}</body></html>")


def icon(name: str) -> str:
    p = {
        "eye": "<path d='M2 12s3.6-6 10-6 10 6 10 6-3.6 6-10 6S2 12 2 12z'/><circle cx='12' cy='12' r='3'/>",
        "flag": "<path d='M5 21V4'/><path d='M5 4h11l-2 4 2 4H5'/>",
        "kinds": "<rect x='3' y='4' width='5' height='5' rx='1'/><rect x='3' y='14' width='5' height='5' rx='1'/><path d='M11 6.5h10M11 16.5h10'/>",
        "chain": "<circle cx='5' cy='12' r='2.5'/><circle cx='19' cy='12' r='2.5'/><path d='M7.5 12h9M14 9l3 3-3 3'/>",
        "target": "<circle cx='12' cy='12' r='8'/><circle cx='12' cy='12' r='3'/>",
        "check": "<path d='M12 3l7 3v5c0 5-3 8-7 10-4-2-7-5-7-10V6z'/><path d='M8.5 12l2.5 2.5 4.5-5'/>",
        "num": "<path d='M9 4L7 20M17 4l-2 16M4 9h16M3 15h16'/>",
        "link": "<path d='M4 7h6v4H4zM14 13h6v4h-6zM10 9h2v6h2'/>",
        "opts": "<circle cx='6' cy='7' r='2'/><circle cx='6' cy='17' r='2'/><path d='M10 7h10M10 17h10'/>",
        "dup": "<rect x='3' y='3' width='12' height='12' rx='2'/><rect x='9' y='9' width='12' height='12' rx='2'/>",
        "ban": "<circle cx='12' cy='12' r='8'/><path d='M6.5 6.5l11 11'/>",
        "noimg": "<path d='M3 3l18 18'/><path d='M2 12s3.6-6 10-6c2 0 3.6.6 5 1.5M22 12s-3.6 6-10 6c-2 0-3.6-.6-5-1.5'/>",
        "img": "<rect x='3' y='5' width='18' height='14' rx='2'/><path d='M3 16l5-5 4 4 3-3 6 6'/>",
        "list": "<path d='M8 6h13M8 12h13M8 18h13M3 6h1M3 12h1M3 18h1'/>",
        "text": "<path d='M4 6h16M4 12h16M4 18h10'/>",
    }[name]
    return (f"<svg class='ic' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='1.8' "
            f"stroke-linecap='round' stroke-linejoin='round'>{p}</svg>")


def walk_page(run: str, ex: dict, why: str, run_counts: dict, run_example: dict | None, model: str,
              corr: bool = False) -> str:
    c = ex["counts"]
    kept_n = c["kept"]
    nprob = len(ex["problems"])
    ncorr_w = sum(q["desc"] == "corrected" for q in ex["questions"])
    ncorr_k = sum(q["desc"] == "corrected" and q["st"] == "kept" for q in ex["questions"])
    out2 = f"{ncorr_w} corrected" if corr else f"{nprob} problems"
    out4 = f"{ncorr_k} corrected" if corr else f"{nprob} problems"
    strip = (
        f"<nav class='strip'>"
        f"<button class='st s1' data-step='1'><span class='n'>1</span><span class='tt'>Inputs</span><span class='sub'>program builds them</span></button>"
        f"<span class='arr'>›</span>"
        f"<button class='st s2' data-step='2'><span class='n'>2</span><span class='tt'>Vision model</span>"
        f"<span class='sub'>one call · {c['written']} questions · {out2}</span></button>"
        f"<span class='arr'>›</span>"
        f"<button class='st s3' data-step='3'><span class='n'>3</span><span class='tt'>Checks</span><span class='sub'>program</span></button>"
        f"<span class='arr'>›</span>"
        f"<button class='st s4' data-step='4'><span class='n'>4</span><span class='tt'>Outputs</span>"
        f"<span class='sub'>{kept_n} questions kept · {out4}</span></button>"
        f"</nav>")
    p1 = ("<section class='panel' data-panel='1'><div class='p1'>"
          "<div class='col big'><h4>Original image <button class='mini' id='allareas'>show all areas</button></h4><div class='stage' id='st1'></div></div>"
          "<div class='col mk'><h4>Marked image" + ("s" if len(ex["marked"]) > 1 else "") + "</h4><div id='marked'></div></div>"
          "<div class='col side'><h4>Object list</h4><div id='chips' class='chips'></div>"
          "<h4>Caption with tags</h4><div id='caption' class='caption'></div>"
          "<p class='hint'>Hover a chip or a phrase</p></div></div></section>")
    kept2 = [q for q in ex["questions"] if q["st"] == "kept" and q["n"] == 2]
    chain_ex = next((q for q in kept2 if q["kind"] == "object"), kept2[0] if kept2 else None)
    kp = "".join(f"<li>{icon(i)}<span>{esc(t)}"
                 + (f"<em class='kpx'>e.g. {tag_text(chain_ex['tq'])}</em>" if i == "chain" and chain_ex else "")
                 + "</span></li>" for i, t in (KEY_POINTS_CORR if corr else KEY_POINTS))
    outimg = ("<div class='col outimg'><h4>Out: questions, clearly wrong descriptions corrected "
              f"<span class='cnt'>{ncorr_w}</span></h4><div id='plist2' class='clist'></div><div class='stage' id='st2'></div></div>"
              if corr else
              "<div class='col outimg'><h4>Out: data problems <a class='more' href='problems.html'>examples of every kind ›</a></h4><div id='plist2' class='plist'></div><div class='stage' id='st2'></div></div>")
    p2 = ("<section class='panel' data-panel='2'><div class='p2'>"
          "<div class='col in'><h4>In</h4><div id='inthumbs' class='inthumbs'></div>"
          f"<div class='inmeta'><span>{icon('list')}{len(ex['objects'])} objects</span><span>{icon('text')}tagged caption</span></div>"
          f"<h4>Prompt, six key points</h4><ul class='kp'>{kp}</ul></div>"
          f"<div class='col model'><div class='mbox'>{icon('eye')}<b>{esc(model)}</b><span>1 call</span></div>"
          "<div class='flow'>→</div></div>"
          f"{outimg}"
          f"<div class='col outq'><h4>Out: questions <span class='cnt'>{c['written']}</span></h4><div id='qlist2' class='qcards'></div></div>"
          "</div></section>")
    checks = [("num", "Numbers exist"), ("chain", "Steps connect"), ("opts", "Options valid"), ("dup", "No duplicates"),
              ("ban", "Object not unusable"), ("noimg", "Yes/no answerable without image")]
    chk = "".join(f"<li>{icon(i)}<span>{esc(t)}</span></li>" for i, t in checks)
    p3 = ("<section class='panel' data-panel='3'><div class='p3'>"
          f"<div class='chk'><h4>Program checks every question</h4><ul class='checks'>{chk}</ul></div>"
          "<div class='bars'><h4>This image</h4><div id='bar_img'></div><h4>Whole run</h4><div id='bar_run'></div></div>"
          "<div class='drop'><h4>One question not kept</h4><div id='dropex'></div></div>"
          "</div></section>")
    p4 = "<section class='panel' data-panel='4'><div id='viewer' class='viewer'></div></section>"
    data = {"ex": ex, "run": run_counts, "runex": run_example, "corr": corr}
    body = (f"{strip}<div class='panels'>{p1}{p2}{p3}{p4}</div>"
            f"<div class='exkey' title='{esc(why)}'>example image {esc(ex['key'])}</div>")
    scripts = (f"<script>const WALK={jdump(data)};</script><script src='assets/viewer.js'></script>"
               f"<script src='assets/walk.js'></script>")
    return page("capqa direct engine: walk-through", "walk", run, body, scripts, corr)


def equal_bins(vals: list, k: int = 5) -> list:
    """k consecutive integer ranges [lo, hi] with about the same number of values each; equal values stay in one
    bin, so each cut is the distinct value whose cumulative count is nearest the i/k quantile."""
    from collections import Counter as _C
    cnt = _C(vals)
    dv = sorted(cnt)
    cum, c = [], 0
    for v in dv:
        c += cnt[v]
        cum.append(c)
    n, cuts, prev = len(vals), [], -1
    for i in range(1, k):
        j = min(range(prev + 1, len(dv) - 1), key=lambda j: (abs(cum[j] - i * n / k), j), default=None)
        if j is None:
            break
        cuts.append(j)
        prev = j
    bins, lo = [], 0
    for j in cuts:
        bins.append((dv[lo], dv[j]))
        lo = j + 1
    bins.append((dv[lo], dv[-1]))
    return bins


def line_chart(bins: list, series: list, xlab: str, width=380, height=330) -> str:
    """bins: [(lo, hi, n_images)]; series: [(name, colour, [value per bin])]. y from 0; value on each point,
    bin range and image count under each point."""
    L, R, T, B = 34, 26, 30 if len(series) > 1 else 18, 50
    pw, ph = width - L - R, height - T - B
    vmax = max([v for _, _, vs in series for v in vs] + [1e-9]) * 1.18
    step = pw / max(1, len(bins) - 1)
    X = [L + i * step for i in range(len(bins))] if len(bins) > 1 else [L + pw / 2]
    out = [f"<svg viewBox='0 0 {width} {height}' class='ch lc'>"]
    for t in range(0, 5):
        yv = vmax * t / 4
        y = T + ph - ph * t / 4
        out.append(f"<line x1='{L}' x2='{width - R}' y1='{y:.1f}' y2='{y:.1f}' stroke='#E6E9E7'/>")
        out.append(svg_text(L - 4, y + 3.5, f"{yv:.0f}" if vmax > 8 else f"{yv:.1f}", 9.5, "end", C["mute"]))
    for x, (lo, hi, n) in zip(X, bins):
        out.append(svg_text(x, T + ph + 15, f"{lo}–{hi}" if lo != hi else f"{lo}", 10.5, "middle", weight=600))
        out.append(svg_text(x, T + ph + 28, f"{n} img", 9.5, "middle", C["mute"]))
    out.append(svg_text(L + pw / 2, height - 3, xlab, 10.5, "middle", C["mute"]))
    lx = L
    for name, col, vs in series:
        pts = " ".join(f"{x:.1f},{T + ph - ph * v / vmax:.1f}" for x, v in zip(X, vs))
        out.append(f"<polyline points='{pts}' fill='none' stroke='{col}' stroke-width='2.5'/>")
        for x, v in zip(X, vs):
            y = T + ph - ph * v / vmax
            out.append(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='3.6' fill='{col}'/>" + svg_text(x, y - 7, f"{v:.1f}", 10.5, "middle", col, 700))
        if len(series) > 1:
            out.append(f"<rect x='{lx}' y='3' width='14' height='4' fill='{col}'/>" + svg_text(lx + 18, 9, name, 10.5, weight=600))
            lx += 30 + 6.5 * len(name)
    out.append("</svg>")
    return "".join(out)


def tag_text(s: str) -> str:
    """Question text with each <words:n> as a blue phrase (no numbers)."""
    out, pos = [], 0
    for m in TAG.finditer(s or ""):
        out.append(esc(s[pos:m.start()]))
        out.append(f"<span class='tg {'m' if m.group(1).strip() == 'the one' else 'q'}'>{esc(m.group(1))}</span>")
        pos = m.end()
    return "".join(out) + esc((s or "")[pos:])


def hbar_line(label: str, v: int, tot: int, col: str) -> str:
    pct = 100 * v / max(1, tot)
    return (f"<div class='hl'><div class='hlt'>{label}: <b>{v}</b> ({pct:.0f}%)</div>"
            f"<div class='hlb'><i style='width:{pct:.1f}%;background:{col}'></i></div></div>")


def stats_page(run: str, S: dict, corr: bool = False) -> str:
    k = S["kind_steps"]
    rows = [(lab, [k[kd].get(n, 0) for n in (1, 2, 3)]) for kd, lab in (("object", "object"), ("multi", "multi-choice"),
                                                                           ("yes_no", "yes / no"))]
    A = [card("Kept questions by kind and steps", hstack(rows, ["1 step", "2 steps", "3 steps"], [C["s1"], C["s2"], C["s3"]]))]
    kc = S["kind_conf"]
    conf = {lv: sum(kc[kd].get(lv, 0) for kd in kc) for lv in ("high", "medium", "low")}
    if any(conf.values()):   # the confidence the vision model gave each kept question
        A.append(card("Kept questions by the model's confidence", donut([(lv, conf[lv], C[lv]) for lv in conf])))
    st = S["status"]
    A.append(card("Written → kept", share_bar([("kept", st["kept"], C["kept"]), ("dropped", st["dropped"], C["dropped"]),
                                               ("answerable without the image", st["guessed"], C["guessed"])])
                  + tiles([(st["written"], "written"), (st["kept"], "kept"), (S["images"], "images")])))
    co = S["cost"]
    A.append(card("Cost (USD)", tiles([(f"${co['per_image']:.4f}", "per image"), (f"${co['per_kept']:.4f}", "per kept question"),
                                       (f"${co['total']:.2f}", "whole run")])
                  + share_bar([("vision model", round(co["vision"], 3), C["q"]), ("text-only yes/no guess", round(co["guess"], 3), C["guessed"])],
                              fmt="${}")))
    so, ex = S["single"], S["single_ex"]
    tot = so["single"] + so["open"]
    exh = ""
    if ex:
        q = ex["q"]
        exh = ("<div class='scx'><div class='scq'>" + tag_text(q["tq"]) + "</div>"
               f"<div class='scr'><span class='lbl'>answer</span><span class='oc' style='--c:var(--a)'><b>{q['ans']['ids'][0]}</b>{esc(q['ans']['p'])}</span></div>"
               "<div class='scr'><span class='lbl'>wrong options</span>"
               + "".join(f"<span class='oc' style='--c:var(--w)'><b>{o['ids'][0] if o['ids'] else ''}</b>{esc(o['p'])}</span>" for o in q["wro"])
               + f"</div><div class='scfrom'>example · image {esc(ex['key'])}</div></div>")
    yn = S["yes_no"]
    ynt = yn["yes"] + yn["no"]
    B = [card("Object questions → single-choice",
              exh + hbar_line("2–4 wrong options → also asked as single-choice", so["single"], tot, C["a"])
              + hbar_line("fewer than 2 wrong options → open question only", so["open"], tot, C["w"])
              + f"<div class='hl'><div class='hlt'>Yes / no answers: yes <b>{yn['yes']}</b> · no <b>{yn['no']}</b></div>"
              f"<div class='hlb two'><i style='width:{100 * yn['yes'] / max(1, ynt):.1f}%;background:var(--q)'></i>"
              f"<i style='width:{100 * yn['no'] / max(1, ynt):.1f}%;background:var(--m)'></i></div></div>", "tall")]
    if corr:   # kept questions labelled kept / corrected by the vision model
        dk = S["desc"]
        nk, nc = dk.get("kept", 0), dk.get("corrected", 0)
        B.append(card("Kept questions: description kept or corrected",
                      share_bar([("kept", nk, C["kept"]), ("corrected", nc, C["corrected"])])
                      + tiles([(nc, "corrected"), (f"{100 * nc / max(1, nk + nc):.0f}%", "share corrected")])
                      + "<a class='more' href='corrections.html'>examples of corrected questions ›</a>"))
    else:
        pr = S["problems"]
        prow = [(lab, [pr.get(key, 0)]) for key, lab in PROBLEM_KINDS_SHORT if pr.get(key)]
        prow += [(kk, [v]) for kk, v in pr.items() if kk not in dict(PROBLEM_KINDS_SHORT)]
        B.append(card(f"Data problems ({sum(pr.values())})",
                      hstack(prow, ["problems"], [C["p"]], label_w=118, legend=False, bar=17, gap=8)
                      + "<a class='more' href='problems.html'>an example of every kind ›</a>"))
    lines = S["lines"]
    Cc = []
    for meas, title in (("all", "Kept questions per image"), ("multi", "Multi-step questions per image")):
        for axis, xl in (("objects", "by number of objects"), ("words", "by caption length in words")):
            bins = lines[axis]
            if meas == "all":
                ser = [("kept", C["kept"], [b["all"] for b in bins])]
            else:
                ser = [("2-step", C["s2"], [b["s2"] for b in bins]), ("3-step", C["s3"], [b["s3"] for b in bins])]
            Cc.append(card(f"{title} · {'objects' if axis == 'objects' else 'caption words'}", line_chart([(b["lo"], b["hi"], b["n"]) for b in bins], ser,
                                                        xl + (" (listed)" if axis == "objects" else ""))))
    body = (f"<div class='sgrid'><div class='sa'>{''.join(A)}</div><div class='sb'>{''.join(B)}</div>"
            f"<div class='sline'>{''.join(Cc)}</div></div>")
    return page("capqa direct engine: the run at a glance", "stats", run, body, corr=corr)


PROBLEM_KINDS_SHORT = (("mask/area", "mask · area"), ("mask/link", "mask · link"), ("caption/wrong", "caption · wrong"),
                       ("caption/unconfirmed", "caption · unconf."), ("unclear_object", "unclear object"))
PROBLEM_KINDS = (("mask/area", "mask · area"), ("mask/link", "mask · link"), ("caption/wrong", "caption · wrong"),
                 ("caption/unconfirmed", "caption · unconfirmed"), ("unclear_object", "unclear object"))
EXAMPLE_RULE = ("per kind: problems about one object first, then problems whose area fits the upright example frame whole (no letterbox), then problems "
                "whose area is 1%-50% of the image; ties by image key and problem order; "
                "one example per image before a second one; up to 5")


CORR_EXAMPLE_RULE = ("kept questions labelled corrected; per image the one with the fewest steps, then the shortest "
                     "question, then question id; images whose pick has one step first, then the others, each group "
                     "in image-key order; at most one per image; up to 12; shown in image-key order")


def corrections_examples(recs: dict, n: int = 12) -> list:
    best = {}
    for k in sorted(recs):
        cs = [q for q in recs[k]["questions"] if q["st"] == "kept" and q["desc"] == "corrected"]
        if cs:
            best[k] = min(cs, key=lambda q: (q["n"], len(q["tq"]), q["id"]))
    order = [k for k in best if best[k]["n"] == 1] + [k for k in best if best[k]["n"] != 1]
    return [{"key": k, "q": best[k]} for k in sorted(order[:n])]


def roles_of(q: dict) -> dict:
    """id -> role letter, as rolesOf in viewer.js (q question object, a answer, w wrong option, m “the one”)."""
    r = {}
    for m in TAG.finditer(q["tq"]):
        for i in [int(x) for x in m.group(2).split(",") if x.strip()]:
            r.setdefault(i, "m" if m.group(1).strip() == "the one" else "q")
    if isinstance(q["ans"], dict):
        for i in q["ans"]["ids"]:
            r[i] = "a"
    for o in q["cor"]:
        for i in o["ids"]:
            r[i] = "a"
    for o in q["wro"]:
        for i in o["ids"]:
            if r.get(i) != "a":
                r[i] = "w"
    for s_ in q["steps"]:
        for i in s_["f"] + s_["t"]:
            r.setdefault(i, "m")
    return r


ROLE_RGB = {"q": (47, 111, 222), "a": (230, 120, 20), "w": (140, 140, 140), "m": (150, 70, 200)}


def highlight_image(img: Image.Image, masks: dict, roles: dict, out_path: Path, side: int = 520) -> None:
    """The question's objects tinted and outlined in their role colour, the rest dimmed (as the viewer draws them)."""
    from scipy.ndimage import binary_dilation
    a = np.asarray(img, dtype=float).copy()
    anym = np.zeros(a.shape[:2], dtype=bool)
    for i in sorted(roles):
        if i in masks and masks[i].shape == anym.shape:
            anym |= masks[i]
    a[~anym] *= 0.6
    for i in sorted(roles):
        m = masks.get(i)
        if m is None or m.shape != anym.shape:
            continue
        c = np.array(ROLE_RGB[roles[i]], dtype=float)
        a[m] = a[m] * 0.7 + c * 0.3
        a[binary_dilation(m, iterations=3) & ~m] = c
    out = Image.fromarray(a.clip(0, 255).astype("uint8"))
    out.thumbnail((side, side), Image.LANCZOS)
    out.save(out_path, quality=82)


def answer_words(q: dict) -> str:
    if q["kind"] == "yes_no":
        return str(q["ans"] or "").upper()
    if q["kind"] == "object":
        return q["ans"]["p"] if q["ans"] else ""
    return ", ".join(o["p"] for o in q["cor"])


def corrections_page(run: str, n_kept: int, n_corr: int, exs: list) -> str:
    nk = n_kept - n_corr
    cards = []
    for e in exs:
        q = e["q"]
        cards.append(
            f"<section class='cx'><a class='cxf' href='browse.html#img={esc(e['key'])}&amp;q={esc(q['id'])}' title='open in Browse'>"
            f"<img src='{esc(e['src'])}' alt=''></a>"
            f"<div class='cxq'>{tag_text(q['tq'])}</div>"
            f"<div class='cxa'><span class='lbl'>answer</span><span class='answ'>{esc(answer_words(q))}</span></div>"
            f"<div class='cxc'><span class='pill d-corrected'>corrected</span>{esc(q['corr'])}</div>"
            f"<div class='scfrom'>image {esc(e['key'])} · {q['n']} step{'s' if q['n'] > 1 else ''}</div></section>")
    head = ("<div class='cxh'><p>Where the caption or the object list is clearly wrong, the vision model writes what the "
            "image shows and labels the question “corrected”, with one sentence on what was wrong.</p>"
            f"<div class='cxbar'>{hbar_line('corrected', n_corr, n_kept, 'var(--corr)')}"
            f"<div class='hlt'>kept questions <b>{n_kept}</b> · description kept <b>{nk}</b> · corrected <b>{n_corr}</b></div></div></div>")
    body = f"{head}<div class='cxgrid' style='--n:{max(1, (len(exs) + 1) // 2)}'>{''.join(cards)}</div>"
    return page("capqa direct engine: corrections", "corrections", run, body, corr=True)


def single_example(recs: dict, ex_key: str) -> dict | None:
    """Shortest kept single-choice object question with 2+ wrong options, from the example image first."""
    for keys in ([ex_key], sorted(recs)):
        qs = [(len(q["tq"]), k, q["id"], q) for k in keys for q in recs[k]["questions"]
              if q["st"] == "kept" and q["kind"] == "object" and "single" in q["forms"] and len(q["wro"]) >= 2 and q["ans"]]
        if qs:
            _, k, _, q = min(qs, key=lambda x: x[:3])
            return {"key": k, "q": q}
    return None


def problems_page(run: str, cards_data: list, total: int) -> str:
    cards = []
    for c in cards_data:
        pct = 100 * c["n"] / max(1, total)
        cards.append(
            f"<section class='pk' data-k='{esc(c['key'])}'><h3>{esc(c['label'])}</h3>"
            f"<div class='pkn'><b>{c['n']}</b> of {total} · {pct:.0f}%</div><div class='hlb'><i style='width:{pct:.1f}%;background:var(--p)'></i></div>"
            "<figure class='pkf'><img alt=''></figure><div class='pkt'><div class='pko'></div><div class='pkw'></div></div>"
            "<div class='pkc'><button data-d='-1'>‹</button><span></span><button data-d='1'>›</button></div></section>")
    body = f"<div class='pgrid' style='--n:{len(cards_data)}'>{''.join(cards)}</div>"
    scripts = f"<script>const PK={jdump(cards_data)};</script><script src='assets/problems.js'></script>"
    return page("capqa direct engine: data problems", "problems", run, body, scripts)


def crop_box(m: np.ndarray) -> tuple:
    """(padded area width, height, crop width, crop height) of problem_crop for this area."""
    H, W = m.shape
    ys, xs = np.nonzero(m)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    pad = max(24, 0.22 * max(x1 - x0, y1 - y0))
    bw, bh = min(W, x1 - x0 + 2 * pad), min(H, y1 - y0 + 2 * pad)
    ch = max(bh, bw / FRAME_ASPECT, 0.7 * H)     # the frame's aspect around the object, some surroundings
    cw = ch * FRAME_ASPECT
    f = min(1.0, W / cw, H / ch)
    return bw, bh, cw * f, ch * f


def fits_frame(m: np.ndarray) -> bool:
    if not m.any():
        return False
    bw, bh, cw, ch = crop_box(m)
    return cw >= bw - 1 and ch >= bh - 1


def problem_crop(img: Image.Image, m: np.ndarray, out_path: Path) -> None:
    """Area outlined in red on a crop of the frame's aspect (FRAME_ASPECT) around the whole area, rest slightly dimmed;
    letterboxed only when the area is wider than that aspect allows."""
    from scipy.ndimage import binary_dilation
    a = np.asarray(img, dtype=float).copy()
    a[~m] *= 0.62
    a[m] = a[m] * 0.82 + np.array([214, 40, 40]) * 0.18
    a[binary_dilation(m, iterations=3) & ~m] = (214, 40, 40)
    out = Image.fromarray(a.astype("uint8"))
    W, H = out.size
    if m.any():
        ys, xs = np.nonzero(m)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
        bw, bh, cw, ch = crop_box(m)
        if cw < bw:                               # object wider than the frame allows: keep it whole (letterboxed)
            cw, ch = bw, min(H, max(ch, bh))
        if ch < bh:
            ch, cw = bh, min(W, max(cw, bh * ar))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        left, top = min(max(0, cx - cw / 2), W - cw), min(max(0, cy - ch / 2), H - ch)
        out = out.crop((int(left), int(top), int(left + cw), int(top + ch)))
    out.thumbnail((640, 640), Image.LANCZOS)
    out.save(out_path, quality=82)


def problem_words(key: str, name: str, quote: str) -> str:
    q = quote.split()
    q = " ".join(q[:10]) + (" …" if len(q) > 10 else "")
    return {"mask/area": f"named ‘{name}’ — the area is not one thing",
            "mask/link": f"named ‘{name}’ — the area is another thing",
            "caption/wrong": f"“{q or name}” — the image shows otherwise",
            "caption/unconfirmed": f"“{q or name}” — cannot be seen in the image",
            "unclear_object": f"named ‘{name}’ — cannot be recognised"}.get(key, name)


def browse_page(run: str, index: list, cells: Counter, corr: bool = False) -> str:
    grid = ["<div class='cellpick'><h4>Size of the image</h4><div class='cg'><span></span>"
            + "".join(f"<span class='hd'>{b}</span>" for b in WORD_BINS)]
    for i, a in enumerate(MASK_BINS):
        grid.append(f"<span class='hd'>{a}</span>")
        for j in range(3):
            k = CELL_KEYS[i * 3 + j]
            grid.append(f"<button data-cell='{esc(k)}'>{cells.get(k, 0)}</button>")
    grid.append("</div><div class='axis'><span>rows: objects</span><span>columns: caption words</span></div>"
                "<button class='all on' data-cell=''>all images</button></div>")
    body = ("<div class='br'><aside>" + "".join(grid) + "<div class='bleg'><span class='bd q'>Q</span>questions"
            "<span class='bd m'>M</span>multi-step"
            + ("<span class='bd p c'>C</span>corrected" if corr else "<span class='bd p'>P</span>data problems")
            + "</div></aside>"
            "<div class='thumbs' id='thumbs'></div></div>"
            "<div class='modal' id='modal'><div class='mbar'><button id='prev'>‹</button><span id='mkey'></span>"
            "<button id='next'>›</button><button id='close'>×</button></div><div id='mview' class='viewer'></div></div>")
    scripts = (f"<script>const INDEX={jdump(index)};</script><script src='assets/viewer.js'></script>"
               f"<script src='assets/browse.js'></script>")
    return page("capqa direct engine: browse", "browse", run, body, scripts, corr)


# ---------------------------------------------------------------- build

def build(run: str, out: Path, bench_arg: str | None) -> None:
    from capqa import tags
    from capqa.paths import Layout
    from capqa.scenes import load_scenes
    rd = ROOT / "data/runs" / run
    tfiles = sorted((rd / "traces").glob("*.json"))
    if not tfiles:
        sys.exit(f"no traces in {rd}")
    traces = {}
    for f in tfiles:
        t = json.loads(f.read_text())
        if t.get("direct_call") and not t["direct_call"].get("error") and "direct_questions" in t:
            traces[t["image_key"]] = t
    bench, set_ = bench_of(rd, {t["scene_id"] for t in traces.values()}, bench_arg)
    scenes = {s["scene_id"]: s for s in load_scenes(Layout(ROOT).scenes(bench, set_))}
    sizes, size_src = size_grid(bench, traces, scenes)
    model = next((c.get("model") for t in traces.values() for c in t["direct_call"].get("calls") or []), "vision model")
    corr = is_corrections_mode(traces)

    if out.exists():
        if not (out / MARKER).exists():
            sys.exit(f"{out} exists and was not written by this script; refusing to wipe it")
        shutil.rmtree(out)
    for d in ("img", "data/img", "assets"):
        (out / d).mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text(run + "\n")

    recs, index, missing = {}, [], []
    S = {"kind_steps": {k: Counter() for k in ("object", "multi", "yes_no")},
         "kind_conf": {k: Counter() for k in ("object", "multi", "yes_no")},
         "status": Counter(), "single": Counter(), "yes_no": Counter(), "problems": Counter(), "desc": Counter(),
         "cost": {"vision": 0.0, "guess": 0.0}}
    per_img, cands = [], []
    for key, t in traces.items():
        scene = scenes[t["scene_id"]]
        b = tags.build(scene, all_masks=True)
        masks = {i: np.asarray(m, dtype=bool) for i, m in b["masks"].items()}
        img = Image.open(real_path(t["image_path"])).convert("RGB")
        W0, H0 = img.size
        s = min(1.0, MAX_SIDE / max(W0, H0))
        if s < 1:
            img = img.resize((round(W0 * s), round(H0 * s)), Image.LANCZOS)
            masks = {i: np.asarray(Image.fromarray(m).resize(img.size, Image.NEAREST)) for i, m in masks.items()}
        W, H = img.size
        img.save(out / "img" / f"{key}.jpg", quality=84)
        th = img.copy()
        th.thumbnail((THUMB, THUMB), Image.LANCZOS)
        th.save(out / "img" / f"{key}_t.jpg", quality=78)
        names = object_names(t)
        listed = [o["id"] for o in t["inputs"]["objects"]]
        for i in listed:
            if i not in masks:
                missing.append(f"{key}:{i}")
        ids = [i for i in listed if i in masks and masks[i].shape == (H, W)]
        rle, layer = rle_layers(masks, ids, (H, W))
        objects = [{"id": i, "name": names.get(i, ("?", ""))[0], "note": names.get(i, ("?", ""))[1],
                    "a": anchor(masks[i]), "px": int(masks[i].sum())} for i in ids]
        _, marked = marked_images(t["direct_call"].get("images") or [])
        qs = [simplify_q(q) for q in t["direct_questions"]]
        shown = [(j, p) for j, p in enumerate(t.get("data_problems") or [])
                 if (p["kind"], p.get("sub") or "") not in HIDDEN_PROBLEMS]
        probs = [{"k": p["kind"], "s": p.get("sub") or "", "ids": p.get("ids") or [], "names": p.get("names") or [],
                  "quote": p.get("quote") or "",
                  "label": PROBLEM_LABEL.get(f"{p['kind']}/{p.get('sub')}" if p.get("sub") else p["kind"], p["kind"])}
                 for _, p in shown]
        cnt = Counter(status_group(q["st"]) for q in qs)
        counts = {"written": len(qs), "kept": cnt["kept"], "dropped": cnt["dropped"], "guessed": cnt["guessed"]}
        vis, gue = trace_cost(t)
        rec = {"key": key, "w": W, "h": H, "img": f"img/{key}.jpg", "size": sizes[key], "objects": objects, "rle": rle,
               "caption": t["inputs"].get("tagged_caption") or "", "questions": qs, "problems": probs, "counts": counts,
               "marked": [], "cost": round(vis + gue, 6), "corr": corr}
        recs[key] = rec | {"marked_all": marked}
        (out / "data/img" / f"{key}.json").write_text(jdump(rec))
        kept = [q for q in qs if q["st"] == "kept"]
        nmulti = sum(q["n"] > 1 for q in kept)
        index.append({"key": key, "t": f"img/{key}_t.jpg", "cell": sizes[key]["cell"], "q": len(kept), "m": nmulti,
                      "p": sum(q["desc"] == "corrected" for q in kept) if corr else len(probs)})
        # run statistics
        for q in kept:
            S["kind_steps"][q["kind"]][min(q["n"], 3)] += 1
            S["kind_conf"][q["kind"]][q["conf"]] += 1
            S["desc"][q["desc"]] += 1
            if q["kind"] == "object":
                S["single"]["single" if "single" in q["forms"] else "open"] += 1
            if q["kind"] == "yes_no" and q["ans"] in ("yes", "no"):
                S["yes_no"][q["ans"]] += 1
        S["status"].update(counts)
        for p in probs:
            S["problems"][f"{p['k']}/{p['s']}" if p["s"] else p["k"]] += 1
        S["cost"]["vision"] += vis
        S["cost"]["guess"] += gue
        per_img.append({"objects": len(t["inputs"]["objects"]), "words": sizes[key]["n_words"], "all": len(kept),
                        "s2": sum(q["n"] == 2 for q in kept), "s3": sum(q["n"] >= 3 for q in kept)})
        for p, (idx, raw) in zip(probs, shown):
            pm = np.zeros((H, W), dtype=bool)
            for i in p["ids"]:
                if i in masks and masks[i].shape == (H, W):
                    pm |= masks[i]
            cands.append({"key": key, "idx": idx, "k": f"{p['k']}/{p['s']}" if p["s"] else p["k"], "ids": p["ids"],
                          "frac": float(pm.mean()), "fits": fits_frame(pm), "quote": p["quote"], "why": raw.get("why") or "",
                          "name": names.get(p["ids"][0], ("?", ""))[0].split(" / ")[0] if p["ids"] else "?"})

    # example image
    ex_key, feats, pool_n = pick_example(recs, corr)
    ex = {k: v for k, v in recs[ex_key].items() if k != "marked_all"}
    for j, m in enumerate(recs[ex_key]["marked_all"], 1):
        im = Image.open(m["path"]).convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
        im.save(out / "img" / f"{ex_key}_m{j}.jpg", quality=84)
        ex["marked"].append({"src": f"img/{ex_key}_m{j}.jpg", "shows": m["shows"]})
    have = [f for f, v in feats.items() if v]
    lack = [f for f, v in feats.items() if not v]
    why = f"rule: {rule_text(corr)}. Pool {pool_n} images. Has {', '.join(have)}" + (f"; lacks {', '.join(lack)}" if lack else "")
    run_counts = {"written": S["status"]["written"], "kept": S["status"]["kept"], "dropped": S["status"]["dropped"],
                  "guessed": S["status"]["guessed"]}
    run_example = None
    if not any(q["st"] != "kept" for q in ex["questions"]):
        for k in sorted(recs):
            nk = [q for q in recs[k]["questions"] if q["st"] != "kept"]
            if nk:
                run_example = {"key": k, "q": sorted(nk, key=lambda q: (q["st"] != "dropped", q["id"]))[0]}
                break

    # stats
    n_img = len(recs)
    S2 = {"kind_steps": S["kind_steps"], "kind_conf": S["kind_conf"], "status": {"written": run_counts["written"], **run_counts}, "images": n_img,
          "single": S["single"], "yes_no": S["yes_no"], "problems": dict(S["problems"].most_common()),
          "desc": dict(S["desc"]),
          "lines": {ax: [{"lo": lo, "hi": hi, "n": len(g), **{m: sum(r[m] for r in g) / len(g) for m in ("all", "s2", "s3")}}
                         for lo, hi in equal_bins([r[ax] for r in per_img], 5)
                         for g in [[r for r in per_img if lo <= r[ax] <= hi]]]
                    for ax in ("objects", "words")},
          "single_ex": single_example(recs, ex_key),
          "cost": {"vision": S["cost"]["vision"], "guess": S["cost"]["guess"], "total": S["cost"]["vision"] + S["cost"]["guess"],
                   "per_image": (S["cost"]["vision"] + S["cost"]["guess"]) / n_img,
                   "per_kept": (S["cost"]["vision"] + S["cost"]["guess"]) / max(1, run_counts["kept"])}}

    # data-problem examples
    pcards, chosen, kind_pick = [], defaultdict(list), {}
    for kk, lab in [x for x in PROBLEM_KINDS if tuple((x[0] + "/").split("/")[:2]) not in HIDDEN_PROBLEMS]:
        cs = sorted([c for c in cands if c["k"] == kk],
                    key=lambda c: (len(c["ids"]) != 1, not c["fits"], not (0.01 <= c["frac"] <= 0.5), c["key"], c["idx"]))
        pick, seen = [], set()
        for c in cs:
            if c["key"] not in seen and len(pick) < 5:
                pick.append(c)
                seen.add(c["key"])
        for c in cs:
            if len(pick) < 5 and c not in pick:
                pick.append(c)
        kind_pick[kk] = pick
        for j, c in enumerate(pick):
            chosen[c["key"]].append((kk, j, c))
        pcards.append({"key": kk, "label": lab, "n": len(cs), "ex": []})
    pk_dir = out / "img/problems"
    pk_dir.mkdir(parents=True, exist_ok=True)
    byk = {c["key"]: c for c in pcards}
    for key in sorted(chosen):
        t = traces[key]
        masks = {i: np.asarray(m, dtype=bool) for i, m in tags.build(scenes[t["scene_id"]], all_masks=True)["masks"].items()}
        img = Image.open(out / "img" / f"{key}.jpg").convert("RGB")
        for kk, j, c in chosen[key]:
            m = np.zeros((img.height, img.width), dtype=bool)
            for i in c["ids"]:
                if i in masks:
                    mi = masks[i]
                    if mi.shape != m.shape:
                        mi = np.asarray(Image.fromarray(mi).resize(img.size, Image.NEAREST))
                    m |= mi
            fn = f"{key}_p{c['idx']}.jpg"
            problem_crop(img, m, pk_dir / fn)
            c["src"] = f"img/problems/{fn}"
    for c in pcards:
        c["ex"] = [{"src": x["src"], "img": x["key"], "ids": x["ids"], "name": x["name"],
                    "what": problem_words(c["key"], x["name"], x["quote"]), "why": x["why"]} for x in kind_pick[c["key"]]]
    if not corr:
        (out / "problems.html").write_text(problems_page(run, pcards, len(cands)), encoding="utf-8")
        (out / "assets/problems.js").write_text(PROBLEMS_JS, encoding="utf-8")
    cexs = []
    if corr:
        cexs = corrections_examples(recs)
        cdir = out / "img/corrections"
        cdir.mkdir(parents=True, exist_ok=True)
        for e in cexs:
            key = e["key"]
            t = traces[key]
            img = Image.open(out / "img" / f"{key}.jpg").convert("RGB")
            masks = {}
            for i, m in tags.build(scenes[t["scene_id"]], all_masks=True)["masks"].items():
                m = np.asarray(m, dtype=bool)
                if m.shape != (img.height, img.width):
                    m = np.asarray(Image.fromarray(m).resize(img.size, Image.NEAREST))
                masks[i] = m
            fn = f"{key}_{e['q']['id']}.jpg"
            highlight_image(img, masks, roles_of(e["q"]), cdir / fn)
            e["src"] = f"img/corrections/{fn}"
        (out / "corrections.html").write_text(
            corrections_page(run, run_counts["kept"], S["desc"].get("corrected", 0), cexs), encoding="utf-8")

    cells = Counter(r["cell"] for r in index)
    (out / "index.html").write_text(walk_page(run, ex, why, run_counts, run_example, model, corr), encoding="utf-8")
    (out / "stats.html").write_text(stats_page(run, S2, corr), encoding="utf-8")
    (out / "browse.html").write_text(browse_page(run, sorted(index, key=lambda r: (CELL_KEYS.index(r["cell"]) if r["cell"] in CELL_KEYS else 9, r["key"])), cells, corr), encoding="utf-8")
    (out / "data/index.json").write_text(jdump(index))
    (out / "assets/site.css").write_text(CSS, encoding="utf-8")
    (out / "assets/viewer.js").write_text(VIEWER_JS, encoding="utf-8")
    (out / "assets/walk.js").write_text(WALK_JS, encoding="utf-8")
    (out / "assets/browse.js").write_text(BROWSE_JS, encoding="utf-8")

    problems = check(out)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"run {run}: {n_img} images, bench {bench}/{set_}, size grid: {size_src}")
    print(f"example image {ex_key}: {why}")
    print(f"mode: {'corrections (no data problems; questions labelled kept / corrected)' if corr else 'data problems'}")
    print(f"questions written {run_counts['written']}, kept {run_counts['kept']}, dropped {run_counts['dropped']}, "
          f"guessed {run_counts['guessed']}; data problems {sum(S['problems'].values())}"
          + (f"; kept questions corrected {S['desc'].get('corrected', 0)}, description kept {S['desc'].get('kept', 0)}"
             if corr else ""))
    print(f"objects without mask: {missing or 'none'}")
    for ax in ("objects", "words"):
        print(f"line-chart bins by {ax}: " + ", ".join(f"{b['lo']}-{b['hi']} ({b['n']} img)" for b in S2["lines"][ax]))
    so = S2["single"]
    print(f"object questions: single-choice {so['single']}, open only {so['open']}; single-choice example: "
          f"{S2['single_ex']['key'] if S2['single_ex'] else None} {S2['single_ex']['q']['id'] if S2['single_ex'] else ''}")
    if corr:
        print(f"corrections examples ({CORR_EXAMPLE_RULE}):")
        for e in cexs:
            print(f"  {e['key']} {e['q']['id']} ({e['q']['n']} step{'s' if e['q']['n'] > 1 else ''})")
    else:
        print(f"data-problem examples ({EXAMPLE_RULE}):")
        for c in pcards:
            print(f"  {c['label']} ({c['n']}): " + "; ".join(f"{x['img']} #{','.join(map(str, x['ids']))} {x['name']}" for x in c["ex"]))
    print(f"output {out}: {size / 1e6:.1f} MB, {sum(1 for f in out.rglob('*') if f.is_file())} files")
    for p in problems:
        print("CHECK FAILED", p)
    if problems:
        sys.exit(1)
    print("checks: links, JSON, prompt lines OK")


def check(out: Path) -> list:
    problems = []
    pages = sorted(out.glob("*.html"))
    for p in pages:
        s = p.read_text(encoding="utf-8")
        for ref in re.findall(r"(?:src|href)=['\"]([^'\"#]+)", s):
            if not re.match(r"^(https?:|mailto:|data:)", ref) and not (out / ref).exists():
                problems.append(f"{p.name}: missing {ref}")
            if re.match(r"^https?:", ref):
                problems.append(f"{p.name}: external resource {ref}")
        for m in re.finditer(r"<script>const \w+=(.*?);</script>", s, re.S):
            try:
                json.loads(m.group(1))
            except Exception as e:
                problems.append(f"{p.name}: inline JSON does not parse ({e})")
    idx = json.loads((out / "data/index.json").read_text())
    for r in idx:
        d = json.loads((out / "data/img" / f"{r['key']}.json").read_text())
        for f in [d["img"], r["t"]]:
            if not (out / f).exists():
                problems.append(f"missing {f}")
        for L in d["rle"]:
            if sum(L[1::2]) != d["w"] * d["h"]:
                problems.append(f"{r['key']}: label map size")
    # no line of any direct system prompt, apart from the six key points
    allowed = {t for _, t in KEY_POINTS + KEY_POINTS_CORR}
    lines = set()
    for pf in (ROOT / "prompts").glob("capqa_direct*_system_*.md"):
        for ln in pf.read_text(encoding="utf-8").splitlines():
            ln = ln.strip().lstrip("#-*0-9. ").strip()
            if len(ln) >= 24 and ln not in allowed:
                lines.add(ln)
    blobs = {f.name: f.read_text(encoding="utf-8") for f in out.rglob("*") if f.suffix in (".html", ".js", ".json", ".css")}
    for name, s in blobs.items():
        s2 = html.unescape(s)
        for ln in lines:
            if ln in s or ln in s2:
                problems.append(f"{name}: contains a prompt line: {ln[:60]}")
    return problems


# ---------------------------------------------------------------- CSS / JS

CSS = r"""
:root{--bg:#F6F7F4;--card:#fff;--ink:#16232B;--mute:#5B6870;--line:#E0E4E1;--chip:#EEF1EF;
--q:#2F6FDE;--a:#E67814;--w:#8C8C8C;--m:#9646C8;--p:#D62828;--kept:#2E7D5B;--drop:#B0B6B3;--guess:#E0A526;--corr:#C2571A}
*{box-sizing:border-box}
html,body{height:100%;margin:0}
body{background:var(--bg);color:var(--ink);font:14px/1.4 -apple-system,"Helvetica Neue",Arial,sans-serif;display:flex;flex-direction:column;overflow:hidden}
main{flex:1;min-height:0;display:flex;flex-direction:column;padding:10px 16px 12px;position:relative}
h3{font-size:14px;margin:0 0 6px}h4{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--mute);margin:0 0 6px;font-weight:600}
button{font:inherit;color:inherit;cursor:pointer}
.top{display:flex;align-items:center;gap:22px;padding:0 16px;height:44px;background:var(--ink);color:#fff;flex:none}
.brand{font-size:15px}.brand span{font-weight:400;opacity:.7}
.top nav{display:flex;gap:4px}.top nav a{color:#fff;text-decoration:none;padding:5px 12px;border-radius:6px;opacity:.75;font-size:13.5px}
.top nav a.on{background:rgba(255,255,255,.16);opacity:1;font-weight:600}
.leg{display:flex;align-items:center;gap:6px;font-size:12px;opacity:.9;margin-left:auto}
.leg i{display:inline-block;width:12px;height:12px;border-radius:3px;background:var(--c);margin-left:8px}
.run{font:11px ui-monospace,Menlo,monospace;opacity:.55}
.ic{width:18px;height:18px;flex:none}
/* strip */
.strip{display:flex;align-items:stretch;gap:6px;flex:none;height:74px;margin-bottom:10px}
.st{display:flex;flex-direction:column;justify-content:center;align-items:flex-start;border:1.5px solid var(--line);background:var(--card);border-radius:10px;padding:6px 14px;text-align:left;position:relative;transition:.15s}
.st .n{position:absolute;top:8px;right:12px;font-size:22px;font-weight:800;opacity:.12}
.st .tt{font-weight:700}.st .sub{font-size:12px;color:var(--mute)}
.st.s1{flex:1.3}.st.s2{flex:2.6}.st.s3{flex:.85;height:56px;align-self:center}.st.s4{flex:2.6}
.st.s1{height:64px;align-self:center}
.st.s2 .tt,.st.s4 .tt{font-size:17px}.st.s3 .tt{font-size:13px}.st.s3 .sub{font-size:11px}
.st.on{border-color:var(--ink);box-shadow:0 2px 0 var(--ink);background:#fff}
.st:not(.on):hover{border-color:#B9C0BC}
.arr{align-self:center;color:#B9C0BC;font-size:22px}
.panels{flex:1;min-height:0;position:relative}
.panel{position:absolute;inset:0;display:none}.panel.on{display:block}
.col{min-width:0;min-height:0;display:flex;flex-direction:column}
.mini{font-size:11px;border:1px solid var(--line);background:var(--card);border-radius:999px;padding:1px 9px;margin-left:8px;text-transform:none;letter-spacing:0}
.mini.on{background:var(--ink);color:#fff}
.hint{font-size:12px;color:var(--mute);margin:6px 0 0}
.exkey{position:absolute;right:18px;bottom:2px;font:10.5px ui-monospace,Menlo,monospace;color:var(--mute);cursor:help}
/* stage */
.stage{flex:1;min-height:0;display:flex;align-items:center;justify-content:center;position:relative}
.sbox{position:relative;border-radius:8px;overflow:hidden;background:#DDE3E0;box-shadow:0 1px 3px rgba(0,0,0,.12)}
.sbox img,.sbox canvas,.sbox svg{position:absolute;inset:0;width:100%;height:100%;display:block}
.sbox svg text{paint-order:stroke;stroke:rgba(0,0,0,.55);stroke-width:3px;font-family:-apple-system,"Helvetica Neue",Arial,sans-serif}
.sbox svg .badge text{stroke:none}
/* step 1 */
.p1{display:grid;grid-template-columns:minmax(0,1.55fr) minmax(0,.8fr) minmax(0,1fr);gap:18px;height:100%}
#marked{display:flex;flex-direction:column;gap:10px;min-height:0;overflow:auto}
#marked figure{margin:0}#marked img{width:100%;border-radius:6px;display:block}
#marked figcaption{font-size:11.5px;color:var(--mute)}
.chips{display:flex;flex-wrap:wrap;gap:5px;margin-bottom:14px;max-height:45%;overflow:auto}
.chip{display:inline-flex;align-items:center;gap:5px;border:1.5px solid var(--c);border-radius:999px;padding:2px 9px 2px 3px;font-size:12.5px;background:var(--card);cursor:default}
.chip b{background:var(--c);color:#fff;border-radius:999px;min-width:20px;height:20px;display:inline-flex;align-items:center;justify-content:center;font-size:11.5px}
.chip.nc{border-style:dashed;color:var(--mute)}
.chip.hot,.caption .ph.hot{box-shadow:0 0 0 3px color-mix(in srgb,var(--c) 35%,transparent)}
.caption{font-size:14.5px;line-height:1.75;overflow:auto;min-height:0}
.caption .ph{border-bottom:3px solid var(--c);background:color-mix(in srgb,var(--c) 13%,transparent);border-radius:3px;padding:0 2px;cursor:default}
.caption .ph sub{font-size:10px;color:var(--c);font-weight:700;margin-left:1px}
/* step 2 */
.p2{display:grid;grid-template-columns:330px 100px minmax(0,1.25fr) minmax(0,1fr);gap:16px;height:100%}
.inthumbs{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:6px;max-width:230px}
.inthumbs figure{margin:0}.inthumbs img{width:100%;border-radius:5px;display:block}.inthumbs figcaption{font-size:11px;color:var(--mute)}
.inmeta{display:flex;gap:12px;font-size:12.5px;margin-bottom:10px}.inmeta span{display:flex;gap:4px;align-items:center}
.kp{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:5px}
.kp li{display:flex;gap:9px;align-items:center;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 9px;font-size:12.5px;font-weight:600;line-height:1.3}
.kpx{display:block;font-style:normal;font-weight:400;font-size:11.5px;color:var(--mute);margin-top:3px}.kpx .tg{font-weight:600}
.kp .ic{color:var(--q);width:20px;height:20px}
.model{justify-content:center;align-items:center;gap:10px}
.mbox{display:flex;flex-direction:column;align-items:center;gap:4px;background:var(--ink);color:#fff;border-radius:12px;padding:14px 8px;width:100%;text-align:center;font-size:12px}
.mbox .ic{width:28px;height:28px}.mbox span{opacity:.7}
.flow{font-size:34px;color:var(--mute)}
.plist{display:flex;flex-wrap:wrap;gap:5px;margin-bottom:8px;flex:none}
.more{float:right;text-transform:none;letter-spacing:0;color:var(--p);font-weight:600;text-decoration:none}
.pchip{display:inline-flex;gap:5px;align-items:center;font-size:12px;border:1.5px solid var(--p);color:var(--p);border-radius:6px;padding:2px 8px;background:var(--card);text-decoration:none}
.pchip:hover{background:var(--p);color:#fff}
.pchip b{font-weight:700}
.qcards{overflow:auto;min-height:0;display:flex;flex-direction:column;gap:6px;padding-right:4px}
.cnt{background:var(--chip);color:var(--ink);border-radius:999px;padding:0 8px;font-size:11px;margin-left:4px}
/* question cards (shared) */
.qc{border:1.5px solid var(--line);background:var(--card);border-radius:8px;padding:6px 9px;cursor:pointer;text-align:left;display:block;width:100%}
.qc:hover{border-color:#B9C0BC}.qc.on{border-color:var(--ink);box-shadow:inset 3px 0 0 var(--ink)}
.qc .qt{font-size:13px;line-height:1.35}
.qc .meta{display:flex;gap:4px;align-items:center;margin-bottom:2px;flex-wrap:wrap}
.qc.nk{opacity:.72;background:#FAFAF8}
.pill{font-size:10.5px;border-radius:999px;padding:0 7px;background:var(--chip);color:var(--ink);font-weight:600;white-space:nowrap}
.pill.k-object{background:#E3ECFB;color:#1E4FA8}.pill.k-multi{background:#F0E6F8;color:#6B2F99}.pill.k-yes_no{background:#E6F2EC;color:#22644A}
.pill.sc{background:#FCEBDD;color:#A4520D}.pill.st-dropped{background:#ECEEED;color:#555}.pill.st-guessed{background:#FBF0D6;color:#8A6200}
.pill.ns{background:transparent;border:1px solid var(--line)}
.pill.d-kept{background:transparent;border:1px solid #CFE3D8;color:var(--kept)}.pill.d-corrected{background:#FBE6D9;color:#9A4310}
.ccr{font-size:12px;line-height:1.35;color:#6E3410;background:#FDF1E8;border-radius:6px;padding:3px 8px;margin-top:4px}
.clist{display:flex;flex-direction:column;gap:5px;overflow:auto;max-height:48%;flex:none;margin-bottom:8px;padding-right:4px}
.clist .qc{cursor:default}
.answ{font-weight:700;color:var(--a);font-size:12.5px}
.tg{border-radius:3px;padding:0 2px;font-weight:600}.tg sub{font-size:9.5px;margin-left:1px;opacity:.85}
.tg.q{color:var(--q);background:color-mix(in srgb,var(--q) 10%,transparent)}
.tg.m{color:var(--m);background:color-mix(in srgb,var(--m) 11%,transparent)}
.tg.a{color:var(--a);background:color-mix(in srgb,var(--a) 12%,transparent)}
.tg.w{color:#666;background:var(--chip)}
/* step 3 */
.p3{display:grid;grid-template-columns:260px minmax(0,1fr) minmax(0,1fr);gap:26px;align-items:start;max-width:1240px;margin:30px auto 0}
.checks{list-style:none;margin:0;padding:0;display:grid;gap:6px}
.checks li{display:flex;gap:8px;align-items:center;font-size:13px;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 10px}
.checks .ic{color:var(--kept)}
.bars h4{margin-top:4px}.bars>div{margin-bottom:18px}
.sbar{display:flex;height:16px;border-radius:999px;overflow:hidden;background:var(--chip)}
.sbar i{display:block;height:100%}
.slab{display:flex;gap:14px;font-size:12.5px;margin-top:5px;flex-wrap:wrap}.slab span{display:flex;align-items:center;gap:5px}
.slab b{font-size:15px}.slab i{width:10px;height:10px;border-radius:2px;display:inline-block}
.drop .qc{cursor:default}
.drop .why{display:inline-flex;margin-top:6px;font-size:12px;color:#8A2A1E;background:#FBE9E6;border-radius:6px;padding:2px 8px}
/* viewer */
.viewer{height:100%}
.vw{display:grid;grid-template-columns:minmax(0,1fr) 500px;gap:16px;height:100%}
.vside{display:flex;flex-direction:column;min-height:0;gap:8px}
.vcap{flex:none;max-height:9.5em;overflow:auto;font-size:13px;line-height:1.6;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:6px 10px}
.vcap .vcl{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.04em;color:var(--mute);margin-right:6px}
.vcap .ph{border-bottom:2.5px solid var(--c);background:color-mix(in srgb,var(--c) 12%,transparent);border-radius:3px;padding:0 2px;cursor:default}
.vcap .ph sub{font-size:9.5px;color:var(--c);font-weight:700;margin-left:1px}
.tabs{display:flex;gap:3px;flex-wrap:nowrap;flex:none}
.tabs button{border:1px solid var(--line);background:var(--card);border-radius:7px;padding:3px 8px;font-size:12px;white-space:nowrap}
.tabs button.on{background:var(--ink);color:#fff;border-color:var(--ink)}
.tabs button.pt.on{background:var(--p);border-color:var(--p)}
.tabs button span{opacity:.6;margin-left:4px}.tabs button:disabled{opacity:.35;cursor:default}
.filt{display:flex;gap:4px;align-items:center;font-size:12px;color:var(--mute);flex:none}
.filt button{border:1px solid var(--line);background:var(--card);border-radius:999px;padding:1px 10px;font-size:12px}
.filt button.on{background:var(--q);color:#fff;border-color:var(--q)}.filt button:disabled{opacity:.35;cursor:default}
.detail{flex:none;background:var(--card);border:1.5px solid var(--ink);border-radius:10px;padding:10px 12px}
.detail .big{font-size:16px;font-weight:600;line-height:1.4;margin-bottom:6px}
.orow{display:flex;flex-wrap:wrap;gap:5px;align-items:center;margin:3px 0;font-size:12.5px}
.oc{display:inline-flex;align-items:center;gap:4px;border-radius:999px;padding:1px 9px 1px 2px;border:1.5px solid var(--c);font-size:12.5px}
.oc b{background:var(--c);color:#fff;border-radius:999px;min-width:19px;height:19px;display:inline-flex;align-items:center;justify-content:center;font-size:11px;padding:0 4px}
.oc.mk{font-weight:600}.yn{font-size:18px;font-weight:800;color:var(--a);letter-spacing:.03em}
.play{display:flex;align-items:center;gap:6px;margin-top:8px;padding-top:8px;border-top:1px solid var(--line)}
.play button{border:1px solid var(--line);background:var(--chip);border-radius:6px;padding:2px 10px;font-size:13px}
.play button.pp{background:var(--q);color:#fff;border-color:var(--q);font-weight:600}
.dots{display:flex;gap:4px}.dots i{width:22px;height:6px;border-radius:3px;background:var(--line)}.dots i.on{background:var(--q)}
.srel{font-size:12.5px;color:var(--mute);margin-left:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.srel b{color:var(--ink)}
.list{flex:1;min-height:0;overflow:auto;display:flex;flex-direction:column;gap:5px;padding-right:4px}
.empty{color:var(--mute);font-size:13px;padding:14px}
.pc{border:1.5px solid var(--line);background:var(--card);border-radius:8px;padding:6px 9px;cursor:pointer;text-align:left;width:100%}
.pc.on{border-color:var(--p);box-shadow:inset 3px 0 0 var(--p)}
.pc .pl{color:var(--p);font-weight:700;font-size:12.5px}.pc .pn{font-size:12.5px}.pc .qu{font-size:12px;color:var(--mute);font-style:italic}
/* stats */
.stats main{overflow:hidden}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));grid-template-rows:repeat(3,minmax(0,1fr));gap:12px;height:100%}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-height:0;display:flex;flex-direction:column;overflow:hidden}
.card .ch{width:100%;max-height:100%;min-height:0;flex:1 1 auto}
.card .ch.hm{max-width:330px;align-self:center}
.cap{font-size:11.5px;color:var(--mute);margin:2px 0 0}
.tiles{display:flex;gap:10px;margin:6px 0}.tile{flex:1;background:var(--chip);border-radius:8px;padding:6px 10px;display:flex;flex-direction:column}
.tile b{font-size:20px}.tile span{font-size:11.5px;color:var(--mute)}
.sgrid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr) minmax(0,2fr);gap:12px;height:100%}
.sa,.sb{display:flex;flex-direction:column;gap:12px;min-height:0}.sa>.card,.sb>.card{flex:1 1 0}.sb>.card.tall{flex:1.55 1 0}
.sline{display:grid;grid-template-columns:1fr 1fr;grid-template-rows:1fr 1fr;gap:12px;min-height:0}
.ch.lc{max-height:100%}
.sline h3{font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.more{color:var(--p);font-weight:600;text-decoration:none;font-size:12.5px;margin-top:4px}
.hl{margin:8px 0 0}.hlt{font-size:12.5px;margin-bottom:3px}.hlb{height:12px;border-radius:999px;background:var(--chip);overflow:hidden;display:flex}
.hlb i{display:block;height:100%}
.scx{background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:8px 10px;margin-bottom:4px}
.scq{font-size:14px;font-weight:600;margin-bottom:6px}.scr{display:flex;flex-wrap:wrap;gap:5px;align-items:center;margin:3px 0}
.lbl{font-size:11px;text-transform:uppercase;letter-spacing:.04em;color:var(--mute);width:112px;white-space:nowrap}
.scfrom{font:10.5px ui-monospace,Menlo,monospace;color:var(--mute);margin-top:4px}
/* problems page */
.pgrid{display:grid;grid-template-columns:repeat(var(--n,4),minmax(0,1fr));gap:16px;height:100%}
.pk{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;display:flex;flex-direction:column;min-height:0}
.pk.hot{border-color:var(--p);box-shadow:0 0 0 2px var(--p)}
.pk h3{color:var(--p);font-size:16px}.pkn{font-size:12.5px;margin-bottom:4px}.pkn b{font-size:18px}
.pkf{margin:10px 0 8px;flex:0 1 auto;width:100%;aspect-ratio:3/5;min-height:0;display:flex;align-items:center;justify-content:center;background:#ECEFED;border-radius:8px;overflow:hidden;position:relative;cursor:help}
.pkf img{width:100%;height:100%;object-fit:contain;display:block}.pkf.none img{display:none}
.pkwhy{display:none;position:absolute;inset:auto 0 0 0;background:rgba(22,35,43,.88);color:#fff;font-size:11.5px;padding:6px 8px}.pkwhy.on{display:block}
.pko{font-size:13px}.pko b{color:#fff;background:var(--p);border-radius:5px;padding:0 5px;margin-right:3px}
.pkw{font-size:16px;font-weight:600;margin-top:4px;min-height:44px}
.pkt{flex:1;display:flex;flex-direction:column;justify-content:center}
.pkc{display:flex;align-items:center;justify-content:center;gap:10px;margin-top:8px;font-size:12px;color:var(--mute)}
.pkc button{border:1px solid var(--line);background:var(--chip);border-radius:6px;padding:1px 12px;font-size:16px}
/* corrections page */
.corrections main{gap:10px}
.cxh{flex:none;display:flex;gap:24px;align-items:center}.cxh p{margin:0;font-size:13.5px;max-width:620px}
.cxbar{flex:1;max-width:520px}.cxbar .hl{margin:0 0 3px}
.cxgrid{flex:1;min-height:0;display:grid;grid-template-columns:repeat(var(--n,6),minmax(0,1fr));grid-auto-rows:minmax(0,1fr);gap:12px}
.cx{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px;display:flex;flex-direction:column;gap:5px;min-height:0;overflow:hidden}
.cxf{flex:0 0 38%;min-height:0;display:flex;align-items:center;justify-content:center;background:#ECEFED;border-radius:7px;overflow:hidden}
.cxf img{width:100%;height:100%;object-fit:contain;display:block}
.cxq{font-size:13px;font-weight:600;line-height:1.35}.cxa{display:flex;gap:6px;align-items:baseline}.cxa .lbl{width:auto}
.cxc{font-size:12px;line-height:1.35;color:#6E3410;background:#FDF1E8;border-radius:6px;padding:4px 7px;overflow:auto;min-height:0}
.cxc .pill{margin-right:5px}
/* browse */
.br{display:grid;grid-template-columns:230px minmax(0,1fr);gap:16px;height:100%}
.cellpick .cg{display:grid;grid-template-columns:44px repeat(3,1fr);gap:4px;align-items:center}
.cellpick .hd{font-size:11.5px;font-weight:600;color:var(--mute);text-align:center}
.cellpick button{border:1px solid var(--line);background:var(--card);border-radius:6px;height:38px;font-weight:700}
.cellpick button.on{background:var(--q);color:#fff;border-color:var(--q)}
.cellpick .all{width:100%;margin-top:8px;height:30px;font-weight:600}
.axis{display:flex;flex-direction:column;font-size:11px;color:var(--mute);margin-top:4px}
.bleg{display:flex;flex-wrap:wrap;gap:6px;align-items:center;font-size:12px;margin-top:18px}
.thumbs{overflow:auto;display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:10px;align-content:start;padding-right:4px}
.th{position:relative;border:0;padding:0;background:#DDE3E0;border-radius:8px;overflow:hidden;aspect-ratio:4/3}
.th img{width:100%;height:100%;object-fit:cover;display:block}
.th .bds{position:absolute;left:5px;bottom:5px;display:flex;gap:3px}
.bd{font-size:11px;font-weight:700;border-radius:5px;padding:1px 5px;color:#fff;display:inline-block}
.bd.q{background:var(--ink)}.bd.m{background:var(--q)}.bd.p{background:var(--p)}
.th:hover{outline:3px solid var(--q)}
.modal{position:fixed;inset:44px 0 0 0;background:var(--bg);display:none;flex-direction:column;padding:8px 16px 12px;z-index:9}
.modal.on{display:flex}.mbar{display:flex;gap:8px;align-items:center;margin-bottom:8px;flex:none}
.mbar button{border:1px solid var(--line);background:var(--card);border-radius:6px;padding:1px 12px;font-size:16px}
.mbar #close{margin-left:auto}.mbar span{font:12px ui-monospace,Menlo,monospace}
.modal .viewer{flex:1;min-height:0}
"""

VIEWER_JS = r"""
'use strict';
const ROLE={q:[47,111,222],a:[230,120,20],w:[140,140,140],m:[150,70,200],p:[214,40,40]};
const PAL=['#E6194B','#3CB44B','#4363D8','#F58231','#911EB4','#2AA9B8','#D4359B','#7FA81E','#B8860B','#008080','#9A6324','#800000','#5A6E00','#000075','#C27C0E','#6A5ACD'];
const TAGRE=/<([^<>]*?):([\d,\s]+)>/g;
function esc(s){return String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function idsOf(s){return s.split(',').map(x=>+x.trim()).filter(x=>x)}
function rgb(c){return `rgb(${c[0]},${c[1]},${c[2]})`}
function hex2rgb(h){return [1,3,5].map(i=>parseInt(h.slice(i,i+2),16))}
function palOf(id){return PAL[(id-1)%PAL.length]}
const H={get(){return Object.fromEntries(new URLSearchParams(location.hash.slice(1)))},
  set(o){const h=H.get();for(const k in o){if(o[k]==null||o[k]==='')delete h[k];else h[k]=o[k]}
    history.replaceState(null,'','#'+new URLSearchParams(h).toString())}};

/* Stage: the image, a canvas with object areas, an SVG with numbers, labels and arrows. */
class Stage{
  constructor(el,d){
    this.el=el;this.d=d;this.W=d.w;this.H=d.h;
    el.innerHTML=`<div class="sbox"><img alt="" src="${esc(d.img)}"><canvas width="${d.w}" height="${d.h}"></canvas><svg viewBox="0 0 ${d.w} ${d.h}" xmlns="http://www.w3.org/2000/svg"></svg></div>`;
    this.box=el.firstChild;this.cv=this.box.querySelector('canvas');this.svg=this.box.querySelector('svg');
    this.ctx=this.cv.getContext('2d');
    const N=d.w*d.h;
    this.L=d.rle.map(r=>{const a=new Uint16Array(N);let p=0;for(let i=0;i<r.length;i+=2){if(r[i])a.fill(r[i],p,p+r[i+1]);p+=r[i+1]}return a});
    this.obj={};for(const o of d.objects)this.obj[o.id]=o;
    this.last=null;
    this.ro=new ResizeObserver(()=>this.fit());this.ro.observe(el);this.fit();
  }
  fit(){const cw=this.el.clientWidth,ch=this.el.clientHeight;if(!cw||!ch)return;
    const s=Math.min(cw/this.W,ch/this.H);this.box.style.width=Math.floor(this.W*s)+'px';this.box.style.height=Math.floor(this.H*s)+'px';
    this.k=this.W/Math.max(1,Math.floor(this.W*s));if(this.last)this.draw(this.last)}
  /* spec: {roles:{id:[r,g,b]}, dim:bool, labels:[{id,text,color}], arrows:[{from,to,n,label,on}], nums:true} */
  draw(spec){
    this.last=spec;const {W,H}=this;const N=W*H;const roles=spec.roles||{};
    const img=this.ctx.createImageData(W,H);const px=img.data;
    const has=Object.keys(roles).length;
    if(has||spec.dim){
      const look=new Array(65536);for(const k in roles)look[k]=roles[k];
      const dimA=spec.dim&&has?105:0;
      const own=new Uint16Array(N);
      for(const L of this.L)for(let p=0;p<N;p++){const v=L[p];if(v&&look[v]&&!own[p])own[p]=v}
      const t=Math.max(1,Math.round(1.6*this.k));
      for(let p=0;p<N;p++){const v=own[p];const j=p*4;
        if(!v){if(dimA){px[j+3]=dimA}continue}
        const c=look[v];const x=p%W,y=(p-x)/W;let edge=false;
        for(let d=1;d<=t&&!edge;d++){
          if(x<d||x>=W-d||y<d||y>=H-d){edge=true;break}
          if(own[p-d]!==v||own[p+d]!==v||own[p-d*W]!==v||own[p+d*W]!==v)edge=true}
        px[j]=c[0];px[j+1]=c[1];px[j+2]=c[2];px[j+3]=edge?255:(spec.fill==null?80:spec.fill)}
    }
    this.ctx.putImageData(img,0,0);
    this.svg.innerHTML=this.overlay(spec);
  }
  clear(){this.draw({roles:{}})}
  anc(id){const o=this.obj[id];return o?o.a:null}
  center(ids){const ps=ids.map(i=>this.anc(i)).filter(Boolean);if(!ps.length)return null;
    return [ps.reduce((s,p)=>s+p[0],0)/ps.length,ps.reduce((s,p)=>s+p[1],0)/ps.length]}
  overlay(spec){
    const k=this.k||1,fs=13*k;let s=`<defs>`;
    const cols={on:'#fff',off:'rgba(255,255,255,.55)'};
    for(const n of ['on','off'])s+=`<marker id="ah-${n}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="${cols[n]}"/></marker>`;
    s+=`</defs>`;
    for(const a of spec.arrows||[]){
      const A=this.center(a.from),B=this.anc(a.to);if(!A||!B)continue;
      const dx=B[0]-A[0],dy=B[1]-A[1],L=Math.hypot(dx,dy)||1;
      const sh=Math.min(16*k,L*.25);const ax=A[0]+dx/L*sh,ay=A[1]+dy/L*sh,bx=B[0]-dx/L*sh,by=B[1]-dy/L*sh;
      const off=L*.18;const mx=(ax+bx)/2-dy/L*off,my=(ay+by)/2+dx/L*off;
      const on=a.on!==false;const w=(on?4.2:2.6)*k;
      s+=`<path d="M${ax} ${ay}Q${mx} ${my} ${bx} ${by}" fill="none" stroke="rgba(0,0,0,.45)" stroke-width="${w+2.4*k}" stroke-linecap="round"/>`;
      s+=`<path d="M${ax} ${ay}Q${mx} ${my} ${bx} ${by}" fill="none" stroke="${on?'#fff':'rgba(255,255,255,.55)'}" stroke-width="${w}" stroke-linecap="round" marker-end="url(#ah-${on?'on':'off'})"/>`;
      const cx=.25*ax+.5*mx+.25*bx,cy=.25*ay+.5*my+.25*by;
      if(a.n){s+=`<g class="badge"><circle cx="${cx}" cy="${cy}" r="${10*k}" fill="${on?'#16232B':'#6b7378'}" stroke="#fff" stroke-width="${1.5*k}"/><text x="${cx}" y="${cy+4.3*k}" font-size="${12*k}" text-anchor="middle" fill="#fff" font-weight="700">${a.n}</text></g>`}
      if(a.label&&on){const words=a.label.split(' ');const lab=words.length>6?words.slice(0,6).join(' ')+' …':a.label;
        s+=`<text x="${cx}" y="${cy+24*k}" font-size="${12*k}" text-anchor="middle" fill="#fff" font-weight="600">${esc(lab)}</text>`}
    }
    const placed=[];
    for(const id in (spec.nums===false?{}:spec.roles||{})){
      const p=this.anc(+id);if(!p)continue;const c=spec.roles[id];const t=String(id);
      const w=(t.length*7.5+10)*k,h=18*k;
      s+=`<g class="badge"><rect x="${p[0]-w/2}" y="${p[1]-h/2}" width="${w}" height="${h}" rx="${4*k}" fill="${rgb(c)}" stroke="#fff" stroke-width="${1.2*k}"/><text x="${p[0]}" y="${p[1]+4.6*k}" font-size="${fs}" text-anchor="middle" fill="#fff" font-weight="700">${t}</text></g>`;
      placed.push(p);
    }
    const rects=placed.map(p=>[p[0]-12*k,p[1]-10*k,p[0]+12*k,p[1]+10*k]);
    const hit=(a)=>rects.some(b=>a[0]<b[2]&&a[2]>b[0]&&a[1]<b[3]&&a[3]>b[1]);
    for(const lb of spec.labels||[]){
      const p=this.anc(lb.id);if(!p)continue;
      const w=(lb.text.length*6.6+14)*k,h=19*k;const x=Math.max(2,Math.min(this.W-w-2,p[0]-w/2));let y=null;
      for(let t=0;t<14&&y==null;t++){for(const sgn of [1,-1]){const yy=sgn>0?p[1]+12*k+t*(h+3*k):p[1]-12*k-h-t*(h+3*k);
        if(yy<2||yy+h>this.H-2)continue;if(!hit([x,yy,x+w,yy+h])){y=yy;break}}}
      if(y==null)y=Math.max(2,Math.min(this.H-h-2,p[1]+12*k));rects.push([x,y,x+w,y+h]);
      s+=`<g class="badge"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${4*k}" fill="${lb.color||'#D62828'}" stroke="#fff" stroke-width="${k}"/><text x="${x+w/2}" y="${y+13.5*k}" font-size="${12*k}" text-anchor="middle" fill="#fff" font-weight="700">${esc(lb.text)}</text></g>`;
    }
    return s;
  }
}

/* text with <words:ids> tags: role per id */
function rolesOf(q){
  const r={};const set=(i,c)=>{if(!r[i]||c==='a'||(c==='w'&&r[i]!=='a'))r[i]=c};
  for(const m of q.tq.matchAll(TAGRE))for(const i of idsOf(m[2]))if(!r[i])r[i]=(m[1].trim()==='the one'?'m':'q');
  if(q.ans&&q.ans.ids)for(const i of q.ans.ids)r[i]='a';
  for(const o of q.cor||[])for(const i of o.ids)r[i]='a';
  for(const o of q.wro||[])for(const i of o.ids)if(r[i]!=='a')r[i]='w';
  for(const s of q.steps||[])for(const i of [...s.f,...s.t])if(!r[i])r[i]='m';
  return r;
}
function tagged(s,roles){let out='',pos=0;
  for(const m of s.matchAll(TAGRE)){out+=esc(s.slice(pos,m.index));const ids=idsOf(m[2]);
    const c=m[1].trim()==='the one'?'m':(roles&&roles[ids[0]])||'q';
    out+=`<span class="tg ${c}">${esc(m[1])}<sub>${ids.join(',')}</sub></span>`;pos=m.index+m[0].length}
  return out+esc(s.slice(pos))}
function capHtml(s){let out='',pos=0;
  for(const m of s.matchAll(TAGRE)){out+=esc(s.slice(pos,m.index));const ids=idsOf(m[2]);
    out+=`<span class="ph" data-id="${ids.join(',')}" style="--c:${palOf(ids[0])}">${esc(m[1])}<sub>${ids.join(',')}</sub></span>`;pos=m.index+m[0].length}
  return out+esc(s.slice(pos))}
function kindLabel(q){return q.kind==='object'?'object':q.kind==='multi'?'multi-choice':'yes / no'}
function pills(q){let s=`<span class="pill k-${q.kind}">${kindLabel(q)}</span>`;
  if(q.kind==='object'&&q.forms.includes('single'))s+=`<span class="pill sc">single-choice</span>`;
  s+=`<span class="pill ns">${q.n} step${q.n>1?'s':''}</span>`;
  if(q.st!=='kept')s+=`<span class="pill st-${q.st==='guessable'?'guessed':'dropped'}">${q.st==='guessable'?'answerable without the image':'dropped'}</span>`;
  if(q.desc)s+=`<span class="pill d-${q.desc==='corrected'?'corrected':'kept'}">${q.desc==='corrected'?'corrected':'kept'}</span>`;
  return s}
function shortAns(q){if(q.kind==='yes_no')return `<span class="answ">${esc(String(q.ans||'').toUpperCase())}</span>`;
  if(q.kind==='object'&&q.ans)return `<span class="answ">→ ${esc(q.ans.p)}</span>`;
  if(q.kind==='multi')return `<span class="answ">→ ${esc(words(q.cor.map(o=>o.p).join(', '),12))}</span>`;return ''}
function qcard(q,on){return `<button class="qc${on?' on':''}${q.st!=='kept'?' nk':''}" data-q="${esc(q.id)}"><div class="meta">${pills(q)}</div><div class="qt">${tagged(q.tq,rolesOf(q))}</div>${shortAns(q)}</button>`}
function oc(o,c,mark){return `<span class="oc${mark?' mk':''}" style="--c:var(--${c})"><b>${o.ids.join(',')}</b>${esc(o.p)}</span>`}
function problemSpec(probs){const roles={},labels=[];
  for(const p of probs){for(const i of p.ids)roles[i]=ROLE.p;if(p.ids.length)labels.push({id:p.ids[0],text:p.label})}
  return {roles,labels,dim:true,fill:60}}
function words(s,n){const w=String(s).split(/\s+/);return w.length>n?w.slice(0,n).join(' ')+' …':s}

/* Viewer: question list with tabs and step filter; the selected question drawn on the stage, with a step player. */
class Viewer{
  constructor(root,d,opt){
    this.d=d;this.opt=opt||{};this.p=this.opt.prefix||'';
    root.innerHTML=`<div class="vw"><div class="stage"></div><div class="vside">${this.opt.caption&&d.caption?`<div class="vcap"><span class="vcl">caption</span>${capHtml(d.caption)}</div>`:''}<div class="tabs"></div><div class="filt"></div><div class="detail"></div><div class="list"></div></div></div>`;
    this.stage=new Stage(root.querySelector('.stage'),d);
    /* caption (browse): hover a tagged phrase to see its objects on the image */
    root.querySelectorAll('.vcap .ph').forEach(e=>{const ids=idsOf(e.dataset.id);
      e.onmouseenter=()=>{this.keep=this.stage.last;const r={};ids.forEach(i=>r[i]=hex2rgb(palOf(i)));this.stage.draw({roles:r,dim:true,fill:95})};
      e.onmouseleave=()=>{if(this.keep)this.stage.draw(this.keep)}});
    this.tabsEl=root.querySelector('.tabs');this.filtEl=root.querySelector('.filt');this.detEl=root.querySelector('.detail');this.listEl=root.querySelector('.list');
    this.kept=d.questions.filter(q=>q.st==='kept');this.nk=d.questions.filter(q=>q.st!=='kept');
    this.T=[['object','Object / single',this.kept.filter(q=>q.kind==='object')],['multi','Multi-choice',this.kept.filter(q=>q.kind==='multi')],
      ['yes_no','Yes / no',this.kept.filter(q=>q.kind==='yes_no')],['nk','Not kept',this.nk]].concat(d.corr?[]:[['prob','Problems',d.problems]]);
    const h=H.get();this.tab=h[this.p+'tab']||(this.T.find(t=>t[2].length)||this.T[0])[0];this.ns=+(h[this.p+'n']||0);this.sel=h[this.p+'q']||null;this.pi=null;
    if(this.sel){const q=d.questions.find(x=>x.id===this.sel);if(q)this.tab=q.st!=='kept'?'nk':q.kind;else this.sel=null}
    this.timer=null;this.step=0;
    this.tabsEl.onclick=e=>{const b=e.target.closest('button');if(!b||b.disabled)return;this.tab=b.dataset.t;this.ns=0;this.sel=null;this.pi=null;this.render(true)};
    this.filtEl.onclick=e=>{const b=e.target.closest('button');if(!b||b.disabled)return;this.ns=+b.dataset.n;this.sel=null;this.render(true)};
    this.listEl.onclick=e=>{const b=e.target.closest('[data-q],[data-p]');if(!b)return;
      if(b.dataset.q){this.sel=b.dataset.q;this.render(false)}else{this.pi=this.pi===+b.dataset.p?null:+b.dataset.p;this.render(false)}};
    this.detEl.onclick=e=>{const b=e.target.closest('button');if(!b)return;const q=this.cur();if(!q)return;
      if(b.dataset.a==='play')this.play(q);else if(b.dataset.a==='prev'){this.stopPlay();this.step=Math.max(1,(this.step||q.n+1)-1);this.drawQ(q)}
      else if(b.dataset.a==='next'){this.stopPlay();this.step=this.step&&this.step<q.n?this.step+1:0;this.drawQ(q)}
      else if(b.dataset.a==='all'){this.stopPlay();this.step=0;this.drawQ(q)}};
    this.render(!this.sel);
  }
  items(){const t=this.T.find(t=>t[0]===this.tab);let L=t?t[2]:[];if(this.tab!=='prob'&&this.ns)L=L.filter(q=>Math.min(q.n,3)===this.ns);return L}
  cur(){return this.d.questions.find(q=>q.id===this.sel)}
  render(autoSel){
    this.stopPlay();
    this.tabsEl.innerHTML=this.T.map(([k,l,L])=>`<button data-t="${k}" class="${k===this.tab?'on':''} ${k==='prob'?'pt':''}" ${L.length?'':'disabled'}>${l}<span>${L.length}</span></button>`).join('');
    const isQ=this.tab!=='prob';
    if(isQ){const base=this.T.find(t=>t[0]===this.tab)[2];const c=[1,2,3].map(n=>base.filter(q=>Math.min(q.n,3)===n).length);
      this.filtEl.innerHTML=`<button data-n="0" class="${this.ns?'':'on'}">all</button>`+[1,2,3].map((n,i)=>`<button data-n="${n}" class="${this.ns===n?'on':''}" ${c[i]?'':'disabled'}>${n} step${n>1?'s':''} · ${c[i]}</button>`).join('');
      this.filtEl.style.display='';}else this.filtEl.style.display='none';
    const L=this.items();
    if(isQ){if(autoSel||!L.find(q=>q.id===this.sel))this.sel=L.length?L[0].id:null;
      this.listEl.innerHTML=L.map(q=>qcard(q,q.id===this.sel)).join('')||'<div class="empty">none</div>';
      const q=this.cur();this.step=0;
      if(q){this.detEl.style.display='';this.detEl.innerHTML=this.detail(q);this.drawQ(q)}else{this.detEl.style.display='none';this.stage.clear()}
    }else{this.sel=null;this.detEl.style.display='none';
      this.listEl.innerHTML=L.map((p,i)=>`<button class="pc${this.pi===i?' on':''}" data-p="${i}"><div class="pl">${esc(p.label)}</div><div class="pn"><b>${p.ids.join(', ')}</b> ${esc(p.names.join(' / '))}</div>${p.quote?`<div class="qu">“${esc(words(p.quote,12))}”</div>`:''}</button>`).join('')||'<div class="empty">no data problem reported</div>';
      this.stage.draw(problemSpec(this.pi==null?L:[L[this.pi]]))}
    H.set({[this.p+'tab']:this.tab,[this.p+'n']:this.ns||'',[this.p+'q']:this.sel||''});
    const on=this.listEl.querySelector('.on');if(on)on.scrollIntoView({block:'nearest'});
  }
  detail(q){
    const r=rolesOf(q);let s=`<div class="meta" style="margin-bottom:4px">${pills(q)}</div><div class="big">${tagged(q.tq,r)}</div>`;
    if(q.kind==='yes_no')s+=`<div class="orow">answer <span class="yn">${esc(String(q.ans||'').toUpperCase())}</span>${q.guess?`<span class="pill st-guessed">text-only guess: ${esc(q.guess)}</span>`:''}</div>`;
    else if(q.kind==='object'){s+=`<div class="orow">answer ${q.ans?oc(q.ans,'a',1):''}</div>`;if(q.wro.length)s+=`<div class="orow">wrong options ${q.wro.map(o=>oc(o,'w')).join('')}</div>`}
    else{s+=`<div class="orow">correct ${q.cor.map(o=>oc(o,'a',1)).join('')}</div><div class="orow">wrong ${q.wro.map(o=>oc(o,'w')).join('')}</div>`}
    if(q.why&&q.why.length)s+=`<div class="orow"><span class="pill st-dropped">${esc(q.why.join(' · '))}</span></div>`;
    if(q.desc==='corrected'&&q.corr)s+=`<div class="ccr"><b>corrected:</b> ${esc(q.corr)}</div>`;
    if(q.steps.length){s+=`<div class="play">${q.steps.length>1?`<button class="pp" data-a="play">▶ play</button><button data-a="prev">‹</button><button data-a="next">›</button>`:''}<button data-a="all">all</button><span class="dots">${q.steps.map(()=>'<i></i>').join('')}</span><span class="srel"></span></div>`}
    return s}
  drawQ(q){
    const r=rolesOf(q),n=q.steps.length,st=this.step;const roles={},arrows=[];
    const named=new Set();for(const m of q.tq.matchAll(TAGRE))if(m[1].trim()!=='the one')for(const i of idsOf(m[2]))named.add(i);
    const show=new Set();
    if(!st||!n){for(const i in r)show.add(+i)}
    else{q.steps.slice(0,st).forEach(s=>{s.f.forEach(i=>show.add(i));s.t.forEach(i=>show.add(i))});named.forEach(i=>{if(r[i]==='q')show.add(i)})}
    for(const i of show){let c=r[i]||'m';if(st&&st<n&&c==='a'&&!q.steps.slice(0,st).some(s=>s.t.includes(i)))continue;
      if(st&&c==='w')continue;roles[i]=ROLE[c]}
    q.steps.forEach((s,j)=>{if(st&&j>=st)return;for(const t of s.t)arrows.push({from:s.f,to:t,n:n>1?j+1:0,label:s.r,on:!st||j===st-1})});
    this.stage.draw({roles,arrows,dim:true});
    const dots=this.detEl.querySelectorAll('.dots i');dots.forEach((d,j)=>d.classList.toggle('on',!st||j<st));
    const sr=this.detEl.querySelector('.srel');if(sr){const s=st?q.steps[st-1]:null;sr.innerHTML=s?`step <b>${st}/${n}</b> · ${esc(words(s.r,7))}`:(n>1?`all ${n} steps`:esc(words(q.steps[0].r,8)))}
  }
  play(q){this.stopPlay();this.step=1;this.drawQ(q);
    this.timer=setInterval(()=>{if(this.step>=q.n){this.stopPlay();this.step=0;this.drawQ(q);return}this.step++;this.drawQ(q)},1300)}
  stopPlay(){if(this.timer){clearInterval(this.timer);this.timer=null}}
}
function statusBar(c){const t=c.written||1;
  return `<div class="sbar"><i style="width:${100*c.kept/t}%;background:var(--kept)"></i><i style="width:${100*c.dropped/t}%;background:var(--drop)"></i><i style="width:${100*c.guessed/t}%;background:var(--guess)"></i></div>`+
  `<div class="slab"><span><b>${c.written}</b>written</span><span><i style="background:var(--kept)"></i><b>${c.kept}</b>kept</span><span><i style="background:var(--drop)"></i><b>${c.dropped}</b>dropped</span><span><i style="background:var(--guess)"></i><b>${c.guessed}</b>answerable without the image</span></div>`}
"""

WALK_JS = r"""
'use strict';
(function(){
const D=WALK.ex;let viewer=null,st1=null,st2=null;
const steps=[...document.querySelectorAll('.st')],panels=[...document.querySelectorAll('.panel')];
function go(n,push){n=String(n);steps.forEach(s=>s.classList.toggle('on',s.dataset.step===n));panels.forEach(p=>p.classList.toggle('on',p.dataset.panel===n));
  if(n==='1'&&!st1)initStep1();if(n==='2'&&!st2)initStep2();if(n==='3')initStep3();if(n==='4'&&!viewer)viewer=new Viewer(document.getElementById('viewer'),D,{});
  if(push!==false){const h=H.get();if(n!=='4'){H.set({step:n,tab:'',n:'',q:''})}else H.set({step:n})}}
steps.forEach(s=>s.onclick=()=>go(s.dataset.step));
/* step 1 */
function initStep1(){
  st1=new Stage(document.getElementById('st1'),D);st1.clear();
  const nm={};D.objects.forEach(o=>nm[o.id]=o);
  document.getElementById('chips').innerHTML=D.objects.map(o=>`<span class="chip${o.note?' nc':''}" data-id="${o.id}" style="--c:${palOf(o.id)}" title="${esc(o.note)}"><b>${o.id}</b>${esc(words(o.name.split(' / ')[0],5))}</span>`).join('');
  let cap='',pos=0;const s=D.caption;
  for(const m of s.matchAll(TAGRE)){cap+=esc(s.slice(pos,m.index));const ids=idsOf(m[2]);
    cap+=`<span class="ph" data-id="${ids.join(',')}" style="--c:${palOf(ids[0])}">${esc(m[1])}<sub>${ids.join(',')}</sub></span>`;pos=m.index+m[0].length}
  document.getElementById('caption').innerHTML=cap+esc(s.slice(pos));
  document.getElementById('marked').innerHTML=D.marked.map((m,i)=>`<figure><img src="${esc(m.src)}" alt=""><figcaption>marked image ${i+1} · objects ${m.shows.join(', ')}</figcaption></figure>`).join('');
  let all=false;const btn=document.getElementById('allareas');
  const showAll=()=>{const r={};D.objects.forEach(o=>r[o.id]=hex2rgb(palOf(o.id)));st1.draw({roles:r,fill:95})};
  const hot=ids=>{document.querySelectorAll('.chip,.ph').forEach(e=>e.classList.toggle('hot',ids&&e.dataset.id.split(',').some(x=>ids.includes(+x))));
    if(!ids){all?showAll():st1.clear();return}const r={};ids.forEach(i=>r[i]=hex2rgb(palOf(i)));st1.draw({roles:r,dim:true,fill:110})};
  document.querySelectorAll('#chips .chip,#caption .ph').forEach(e=>{e.onmouseenter=()=>hot(e.dataset.id.split(',').map(Number));e.onmouseleave=()=>hot(null)});
  btn.onclick=()=>{all=!all;btn.classList.toggle('on',all);hot(null)};
}
/* step 2 */
function initStep2(){
  const th=[{src:D.img,cap:'original'}].concat(D.marked.map((m,i)=>({src:m.src,cap:'marked '+(i+1)})));
  document.getElementById('inthumbs').innerHTML=th.map(t=>`<figure><img src="${esc(t.src)}" alt=""><figcaption>${t.cap}</figcaption></figure>`).join('');
  st2=new Stage(document.getElementById('st2'),D);const base={roles:{}};st2.draw(base);
  const pl=document.getElementById('plist2');
  if(WALK.corr){const cq=D.questions.filter(q=>q.desc==='corrected');
    pl.innerHTML=cq.map(q=>`<div class="qc" data-q="${esc(q.id)}"><div class="qt">${tagged(q.tq,rolesOf(q))}</div><div class="ccr">${esc(q.corr)}</div></div>`).join('')||'<span class="hint">no corrected question</span>';
    pl.querySelectorAll('.qc').forEach(b=>{const q=D.questions.find(x=>x.id===b.dataset.q);
      b.onmouseenter=()=>{const r=rolesOf(q),roles={};for(const i in r)roles[i]=ROLE[r[i]];st2.draw({roles,dim:true})};
      b.onmouseleave=()=>st2.draw(base)})}
  else{pl.innerHTML=D.problems.map((p,i)=>`<a class="pchip" href="problems.html#k=${encodeURIComponent(p.s?p.k+'/'+p.s:p.k)}" data-i="${i}">${esc(p.s?p.k+' · '+p.s:p.k.replace('_',' '))} <b>#${p.ids.join(', #')}</b></a>`).join('')||'<span class="hint">no data problem</span>';
  pl.querySelectorAll('.pchip').forEach(a=>{const p=D.problems[+a.dataset.i];
    a.onmouseenter=()=>{const r={};p.ids.forEach(i=>r[i]=ROLE.p);st2.draw({roles:r,dim:true,fill:60,nums:false})};
    a.onmouseleave=()=>st2.draw(base)})}
  const ql=document.getElementById('qlist2');ql.innerHTML=D.questions.map(q=>qcard(q,false)).join('');
  ql.querySelectorAll('.qc').forEach(b=>{const q=D.questions.find(x=>x.id===b.dataset.q);
    b.onmouseenter=()=>{const r=rolesOf(q),roles={};for(const i in r)roles[i]=ROLE[r[i]];st2.draw({roles,dim:true,arrows:q.steps.flatMap((s,j)=>s.t.map(t=>({from:s.f,to:t,n:q.n>1?j+1:0})))})};
    b.onmouseleave=()=>st2.draw(base);
    b.onclick=()=>{H.set({step:4,q:q.id,tab:'',n:''});viewer=null;document.getElementById('viewer').innerHTML='';go(4,false);H.set({step:4})}});
}
/* step 3 */
let s3=false;
function initStep3(){if(s3)return;s3=true;
  document.getElementById('bar_img').innerHTML=statusBar(D.counts);document.getElementById('bar_run').innerHTML=statusBar(WALK.run);
  let q=D.questions.filter(q=>q.st!=='kept').sort((a,b)=>(a.st!=='dropped')-(b.st!=='dropped'))[0],from='';
  if(!q&&WALK.runex){q=WALK.runex.q;from=`<div class="hint">from image ${esc(WALK.runex.key)}</div>`}
  const el=document.getElementById('dropex');
  if(!q){el.innerHTML='<div class="hint">every question kept</div>';return}
  const why=q.st==='guessable'?`Answerable without the image (text-only guess “${esc(q.guess)}”)`:esc((q.why||[]).join(' · ')||'dropped');
  el.innerHTML=qcard(q,false)+`<div class="why">${why}</div>`+from;
}
const h=H.get();go(h.step||'1',false);
})();
"""

PROBLEMS_JS = r"""
'use strict';
(function(){
function esc(s){return String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
const want=new URLSearchParams(location.hash.slice(1)).get('k');
document.querySelectorAll('.pk').forEach(el=>{const c=PK.find(x=>x.key===el.dataset.k);let i=0;
  if(want&&want===c.key)el.classList.add('hot');
  const img=el.querySelector('img'),fig=el.querySelector('.pkf'),o=el.querySelector('.pko'),w=el.querySelector('.pkw'),n=el.querySelector('.pkc span');
  const why=document.createElement('div');why.className='pkwhy';fig.appendChild(why);
  function show(){if(!c.ex.length){fig.classList.add('none');o.textContent='none in this run';el.querySelector('.pkc').style.visibility='hidden';return}
    const e=c.ex[i];img.src=e.src;fig.title=e.why;why.textContent=e.why;why.classList.remove('on');
    o.innerHTML=`<b>#${e.ids.join(', #')}</b> ${esc(e.name)}`;w.textContent=e.what;n.textContent=`${i+1} / ${c.ex.length}`}
  fig.onclick=()=>why.classList.toggle('on');
  el.querySelectorAll('.pkc button').forEach(b=>b.onclick=()=>{i=(i+ +b.dataset.d+c.ex.length)%c.ex.length;show()});
  show()});
})();
"""

BROWSE_JS = r"""
'use strict';
(function(){
const th=document.getElementById('thumbs'),modal=document.getElementById('modal');let cell='',list=INDEX,cur=-1;
function draw(){list=INDEX.filter(r=>!cell||r.cell===cell);
  th.innerHTML=list.map((r,i)=>`<button class="th" data-i="${i}" title="${r.key}"><img loading="lazy" src="${r.t}" alt=""><span class="bds"><span class="bd q">${r.q}</span><span class="bd m">${r.m}</span><span class="bd p">${r.p}</span></span></button>`).join('');
  document.querySelectorAll('.cellpick button').forEach(b=>b.classList.toggle('on',b.dataset.cell===cell))}
document.querySelectorAll('.cellpick button').forEach(b=>b.onclick=()=>{cell=b.dataset.cell;H.set({cell});draw()});
th.onclick=e=>{const b=e.target.closest('.th');if(b)open(+b.dataset.i,true)};
async function open(i,fresh){if(i<0||i>=list.length)return;cur=i;const r=list[i];
  if(fresh)H.set({img:r.key,tab:'',n:'',q:''});else H.set({img:r.key});
  document.getElementById('mkey').textContent=`${r.key} · ${i+1} / ${list.length}`;modal.classList.add('on');
  const el=document.getElementById('mview');el.innerHTML='<div class="empty">loading…</div>';
  try{const d=await (await fetch(`data/img/${r.key}.json`)).json();if(cur===i)new Viewer(el,d,{caption:true})}
  catch(e){el.innerHTML='<div class="empty">could not load the image data (open the site through the local server)</div>'}}
document.getElementById('close').onclick=()=>{modal.classList.remove('on');cur=-1;H.set({img:'',tab:'',n:'',q:''})};
document.getElementById('prev').onclick=()=>open(cur-1,true);document.getElementById('next').onclick=()=>open(cur+1,true);
document.addEventListener('keydown',e=>{if(cur<0)return;if(e.key==='Escape')document.getElementById('close').click();
  if(e.key==='ArrowLeft')open(cur-1,true);if(e.key==='ArrowRight')open(cur+1,true)});
const h=H.get();cell=h.cell||'';draw();
if(h.img){const i=list.findIndex(r=>r.key===h.img);if(i>=0)open(i,false)}
})();
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run id under data/runs/")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--bench", default=None, help="bench set, when the run has no manifest yet (else read from it)")
    a = ap.parse_args()
    build(a.run, a.out, a.bench)
