"""One image through capqa direct mode: tags -> marked images -> ONE image call -> program checks -> yes / no guess.

Per image:

1. ``tags.build`` numbers the objects (the caption's objects in order of first mention, then, with ``review_all_masks``,
   every other mask of the scene) and tags the caption ``<phrase:number>``.
2. ``marks.ensure`` draws the original image with the objects marked and numbered (layout ``marks_layout``).
3. One call with the ``reviewer`` role: the system prompt, the original image and the marked images, then the user
   prompt (object list and tagged caption). It returns ``{"questions": [...], "data_problems": [...]}``
   (``data_problems`` may be absent; it is then read as []). An image with fewer than ``direct_min_things`` listed
   objects (default 2) gets no call (``direct_skipped: "few_objects"``).
4. The program checks everything and drops nothing silently (``direct_problems``, ``direct_question``): every
   question gets ``status`` kept / dropped / duplicate / guessable with ``reasons`` (why it is not kept) and ``flags``
   (recorded only). Questions are of three kinds (object, multi, yes_no), each with its ``steps``. An object question
   has ``forms`` ["open"] or, with 2 to 4 valid wrong options, ["open", "single"]. A question that uses an object the
   same response reported as a mask problem (area) or an unclear object is dropped (USES_REPORTED_OBJECT). A later
   kept question with the same kind and text is a duplicate.
5. ``yes_no_guess``: a text-only model (``guesser`` role, no image) guesses each kept yes / no question from its
   words; guessed rightly and surely -> ``guessable``.

Trace (one JSON per image): ``scene_id``, ``image_key``, ``image_path``, ``inputs`` (tagged caption, objects, phrases,
stats, marks), ``direct_call`` (prompts, system, user, images, raw, parsed, error, calls), ``direct_questions``,
``data_problems``, ``direct_guess_calls``; ``questions`` is always empty and ``write`` is ``{"skipped": "direct"}``.

Config keys read here: ``direct_system_prompt``, ``direct_user_prompt``, ``direct_min_things``,
``direct_option_words_after_tag``, ``question_tags`` (must be true), ``review_all_masks``, ``marks_layout``,
``review_marks`` (false: the original image only), ``yes_no_guess`` (needs a ``guesser`` role).
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from . import marks, tags
from .calls import CallLog, Role, call_json, fill, load_prompt
from .util import validate_schema

TRACE_SCHEMA = "capqa_trace.v1"
GUESS_PROMPT = "capqa_yes_no_guess_system.v1"          # yes_no_guess: text only, no image
GUESS_OUTPUT = {"type": "object", "required": ["guess", "sure"],
                "properties": {"guess": {"enum": ["yes", "no"]}, "sure": {"type": "boolean"}}}
TAG = re.compile(r"<([^<>]+?):\s*(\d+(?:\s*,\s*\d+)*)\s*>")
STR, NUM = {"type": "string"}, {"type": "number"}
QUESTION = {"type": "object", "required": ["direction", "question", "objects", "answer", "confidence"], "properties": {
    "direction": {"type": "string", "enum": ["forward", "reverse"]}, "question": STR, "confidence": NUM,
    "objects": {"type": "array", "items": {"type": "object", "required": ["phrase", "ids"], "properties": {
        "phrase": STR, "ids": {"type": "array", "items": {"type": "integer"}, "min": 1}}}},
    "answer": {"type": "object", "required": ["phrase", "ids"], "properties": {
        "phrase": STR, "ids": {"type": "array", "items": {"type": "integer"}, "min": 1}}}}}
LEVELS = ("low", "medium", "high")           # the confidence levels a question may carry
RELATION_KINDS = ("spatial", "interactional", "functional", "social", "emotional", "other")
_ASKS = re.compile(r"^\s*(?:(?:on|in|at|to|with|by|under|behind|beside|near|from|of|for|into|onto|over|above|below|against|"
                   r"around|through|across|along|between|among|inside|outside|next to|in front of|on top of)\s+)?(what|who|whom|whose|which)\b", re.I)
_WH = re.compile(r"^\s*(what|who|whom|whose|which|where|when|why|how)\b", re.I)
NUMBER_IN_TEXT = re.compile(r"<[^<>]*:\d|\b(?:object|number|mask)\s*#?\d+\b|#\d+", re.I)   # program_check: NUMBER_IN_QUESTION


def relation_kinds(v):
    """The model's relation label: a non-empty list of RELATION_KINDS, lower-cased, de-duplicated in order -> that
    list; anything else -> None."""
    if not isinstance(v, list) or not v:
        return None
    out = []
    for x in v:
        if not isinstance(x, str) or x.strip().lower() not in RELATION_KINDS:
            return None
        if x.strip().lower() not in out:
            out.append(x.strip().lower())
    return out


def _level(v):
    """" High " -> "high"; anything that is not a string is unchanged (the check reports it)."""
    return v.strip().lower() if isinstance(v, str) else v


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _untag(s: str) -> str:
    """``<a man:4> leans toward <a young boy:5>`` -> ``a man leans toward a young boy``."""
    return re.sub(r":\d+(?:\s*,\s*\d+)*>", "", s).replace("<", "")


def _int(v):
    """2 / 2.0 / "2" / "#2" -> 2; anything else unchanged (the check reports it)."""
    if isinstance(v, bool):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str) and re.fullmatch(r"\s*#?\d+\s*", v):
        return int(v.strip().lstrip("#"))
    return v


def _ids(o: dict) -> dict:
    """{"phrase", "id": 2} or {"phrase", "ids": ["2"]} -> {"phrase", "ids": [2]}"""
    ids = o.get("ids") if isinstance(o.get("ids"), list) else [o["id"]] if "id" in o else o.get("ids")
    return {**{k: v for k, v in o.items() if k != "id"}, "ids": [_int(i) for i in ids] if isinstance(ids, list) else ids}


def normalize_question(q):
    if not isinstance(q, dict):
        return q
    q = dict(q)
    if isinstance(q.get("objects"), list):
        q["objects"] = [_ids(o) if isinstance(o, dict) else o for o in q["objects"]]
    if isinstance(q.get("answer"), dict):
        q["answer"] = _ids(q["answer"])
    if isinstance(q.get("direction"), str):
        q["direction"] = q["direction"].strip().lower()
    if isinstance(q.get("confidence"), str):
        q["confidence"] = _level(q["confidence"])
    return q


def program_check(q: dict, quote, caption: str, known: set) -> dict:
    """The structural checks of an object question in its parsed form -> {reviewable, flags}. ``reviewable`` is false
    when the structure is broken (STRUCTURE) or a number is not listed (UNKNOWN_NUMBER); every other finding is a
    flag."""
    errs = validate_schema(q, QUESTION)
    if errs:
        return {"reviewable": False, "flags": [{"code": "STRUCTURE", "detail": "; ".join(errs[:4])}]}
    flags = []
    used = [i for o in q["objects"] for i in o["ids"]]
    unknown = sorted({i for i in used + q["answer"]["ids"] if i not in known})
    if unknown:
        return {"reviewable": False, "flags": [{"code": "UNKNOWN_NUMBER", "detail": f"not in the caption: {unknown}"}]}
    if not isinstance(quote, str) or not quote.strip() or _norm(_untag(quote)) not in _norm(caption):
        flags.append({"code": "QUOTE_NOT_IN_CAPTION", "detail": str(quote)[:200]})
    if not _ASKS.search(q["question"]):
        flags.append({"code": "NOT_WHAT_WHO_WHICH", "detail": q["question"][:80]})
    if NUMBER_IN_TEXT.search(q["question"]):
        flags.append({"code": "NUMBER_IN_QUESTION", "detail": q["question"][:80]})
    both = sorted(set(q["answer"]["ids"]) & set(used))
    if both:
        flags.append({"code": "ANSWER_NAMED_IN_QUESTION", "detail": f"number {both} is also bound in the question"})
    for o in q["objects"]:       # "a bright sky" in "What is under the bright sky?" is the same phrase
        if re.sub(r"^(?:a|an|the)\s+", "", _norm(o["phrase"])) not in _norm(q["question"]):
            flags.append({"code": "PHRASE_NOT_IN_QUESTION", "detail": o["phrase"][:80]})
    if not 0.0 <= float(q["confidence"]) <= 1.0:
        flags.append({"code": "CONFIDENCE_RANGE", "detail": str(q["confidence"])})
    groups = [o["phrase"] for o in q["objects"] if len(o["ids"]) > 1]
    if groups:                   # several objects on the question's side
        flags.append({"code": "GROUP_IN_QUESTION", "detail": "; ".join(groups)[:80]})
    if len(q["answer"]["ids"]) > 1:
        flags.append({"code": "GROUP_ANSWER", "detail": f'{q["answer"]["phrase"][:60]} -> {q["answer"]["ids"]}'})
    return {"reviewable": True, "flags": flags}


def parse_tagged(text) -> dict:
    """``What is <the man:3> holding?`` -> {question: "What is the man holding?", spans: [{phrase, start, end, ids}], error}.
    start / end index the clean question. error: no tag, an empty phrase, or a "<" / ">" left over (a malformed, unclosed
    or nested tag)."""
    if not isinstance(text, str) or not text.strip():
        return {"question": text, "spans": [], "error": "no question text"}
    parts, spans, pos, n = [], [], 0, 0
    for m in TAG.finditer(text):
        before = text[pos:m.start()]
        parts.append(before)
        n += len(before)
        phrase = m.group(1).strip()
        if not phrase:
            return {"question": text, "spans": [], "error": f"empty phrase in {m.group(0)!r}"}
        spans.append({"phrase": phrase, "start": n, "end": n + len(phrase),
                      "ids": [int(x) for x in re.split(r"\s*,\s*", m.group(2))]})
        parts.append(phrase)
        n += len(phrase)
        pos = m.end()
    clean = "".join(parts) + text[pos:]
    if "<" in clean or ">" in clean:
        return {"question": text, "spans": [], "error": f"malformed tag: {clean[:80]!r}"}
    if not spans:
        return {"question": text, "spans": [], "error": "no tag"}
    return {"question": clean, "spans": spans, "error": None}


def from_tagged(q: dict, object_ids: dict) -> tuple:
    """A question with a tagged question text -> (question with the clean text, objects, tagged_question, spans,
    answer_object_ids; error | None). object_ids: capqa number -> dataset object_id."""
    p = parse_tagged(q.get("question"))
    if p["error"]:
        return {**q, "tagged_question": q.get("question")}, p["error"]
    ans = q.get("answer") if isinstance(q.get("answer"), dict) else {}
    out = {**q, "question": p["question"], "tagged_question": q["question"],
           "objects": [{"phrase": s["phrase"], "ids": s["ids"]} for s in p["spans"]],
           "spans": [{**s, "object_ids": [object_ids.get(i) for i in s["ids"]]} for s in p["spans"]]}
    if isinstance(ans.get("ids"), list):
        out["answer_object_ids"] = [object_ids.get(i) for i in ans["ids"]]
    return out, None


def _textkey(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower().rstrip("?").strip()


def _id_list(v) -> list | None:
    """3 / [3] / ["3", 4] -> [3] / [3] / [3, 4]; None when it is not a list of numbers."""
    v = v if isinstance(v, list) else [v]
    v = [_int(i) for i in v]
    return v if v and all(isinstance(i, int) and not isinstance(i, bool) for i in v) else None


_CLOSE = re.compile(r":\s*(\d+(?:\s*,\s*\d+)*)\s*>")
_OPENING = re.compile(r"^\s*(?:who|what|which(?:\s+[^<>\s]+)*?)\s+(?:is|are|was|were)\s*$", re.I)


def _flatten_tag(s: str, i: int, rel_of: dict) -> tuple:
    """s[i] == "<": one tag, flattened -> (text, index after it). A tag with inner tags, "<own words <inner:2>:3>",
    becomes "<head:3> rest <inner:2>": the outer tag's own words are those before the first inner "<"; when they end
    with the relation of the step that finds this thing (rel_of[3]), that relation follows the tag, as in
    "<the one:3> immediately to the left of <...:2>"; otherwise all own words stay in the tag. -> (None, i) when the
    tag is not closed."""
    j, own = i + 1, ""
    while j < len(s) and s[j] != "<" and not _CLOSE.match(s, j):
        own += s[j]
        j += 1
    m = _CLOSE.match(s, j) if j < len(s) else None
    if m:                                       # no inner tag: unchanged
        return s[i:m.end()], m.end()
    if j >= len(s):
        return None, i
    rest = ""
    while j < len(s) and not _CLOSE.match(s, j):
        if s[j] == "<":
            t, j = _flatten_tag(s, j, rel_of)
            if t is None:
                return None, i
            rest += t
        else:
            rest += s[j]
            j += 1
    m = _CLOSE.match(s, j) if j < len(s) else None
    if not m:
        return None, i
    head, ids = own.strip(), m.group(1)
    rel = rel_of.get(tuple(int(x) for x in re.split(r"\s*,\s*", ids)))
    if rel and head.lower().endswith(" " + rel.lower()) and len(head) > len(rel) + 1:
        head, rest = head[:-len(rel)].strip(), head[-len(rel):] + " " + rest.strip()
    return f"<{head}:{ids}> " + re.sub(r"\s+", " ", rest).strip(), m.end()


def repair_tags(text, answer_ids, steps=None) -> str:
    """Two tag mistakes of a question, repaired before the tags are read (no model call).
    a. nested tags are flattened (_flatten_tag);
    b. the answer tagged directly after the question's opening words ("Who is <the one:24> standing ...", the first
       tag, with exactly the answer's numbers) is removed with its words: "Who is standing ...", only when the words
       after it start with the relation of the last step (not before a clause such as "whose ..." or
       "that ... is standing on"). Any other tag with the answer's numbers stays (ANSWER_NAMED_IN_QUESTION).
    -> the repaired text (the same text when nothing applies, or when a nested tag is not closed)."""
    if not isinstance(text, str):
        return text
    rel_of = {}
    for st in steps if isinstance(steps, list) else []:
        to = _id_list(st.get("to")) if isinstance(st, dict) else None
        if to and isinstance(st.get("relation"), str) and st["relation"].strip():
            rel_of.setdefault(tuple(to), st["relation"].strip())
    out, i = "", 0
    while i < len(text):
        if text[i] == "<":
            t, j = _flatten_tag(text, i, rel_of)
            if t is None:
                return text
            out, i = out + t, j
        else:
            out, i = out + text[i], i + 1
    m = TAG.search(out)
    ans = sorted(_id_list(answer_ids) or [])
    last = steps[-1].get("relation") if isinstance(steps, list) and steps and isinstance(steps[-1], dict) else None
    last = re.sub(r"\s+", " ", last).strip().lower() if isinstance(last, str) else ""
    after = re.sub(r"\s+", " ", out[m.end():]).strip().lower() if m else ""
    if (m and ans and last and sorted(int(x) for x in re.split(r"\s*,\s*", m.group(2))) == ans
            and _OPENING.match(out[:m.start()]) and after.startswith(last)):
        out = out[:m.start()].rstrip() + " " + out[m.end():].lstrip()
    return out


DIRECT_OUTPUT = {"type": "object", "required": ["questions"],          # a missing data_problems is read as []
                 "properties": {"data_problems": {"type": "array"}, "questions": {"type": "array"}}}
DIRECT_KINDS = ("object", "multi", "yes_no")
DESCRIPTIONS = ("kept", "corrected")        # a question's description label
PROBLEM_KINDS = ("mask", "caption_wrong", "caption_unconfirmed", "unclear_object", "caption")
PROBLEM_SUBS = {"mask": ("area", "link"), "caption": ("wrong", "unconfirmed"), "unclear_object": ("",)}
REPORTED_OBJECT_KINDS = ("mask", "unclear_object")     # a question that uses such an object is dropped (see excludes)
CAPTION_KINDS = ("caption_wrong", "caption_unconfirmed", "caption")   # their quote must be words of the caption
MIN_MULTI, MAX_MULTI = 3, 5                 # options of a multi question, correct and wrong together
MIN_SINGLE_WRONG, MAX_SINGLE_WRONG = 2, 4   # valid wrong options that give an object question its single-choice form


def object_names(o: dict) -> str:
    """The names of a listed object as the object list gives them (caption phrases, else group phrases, else the
    dataset label)."""
    return " / ".join(o.get("phrases") or o.get("group_phrases") or []) or tags.readable_label(o.get("label"))


def direct_problems(items, objects: list, caption: str) -> list:
    """The ``data_problems`` of the response, checked (no model) and never dropped. Each -> {kind, sub, ids,
    object_ids, names, quote, why, valid, flags}. Flags: STRUCTURE (not an object), KIND_INVALID, SUB_INVALID,
    IDS_INVALID (not numbers), NO_IDS, UNKNOWN_NUMBER, WHY_MISSING, QUOTE_NOT_IN_CAPTION (the caption kinds: the quote,
    tags removed, is not in the caption, letter case and spaces ignored). ``valid``: a known kind and a non-empty list
    of listed numbers (a SUB_INVALID entry stays valid).

    Kinds mask / caption / unclear_object, each entry with ``sub`` (PROBLEM_SUBS: area or link, wrong or unconfirmed,
    ""), trimmed and lower-cased; ``sub`` is None when the entry has no ``sub`` key. SUB_INVALID: an entry with a
    ``sub`` key whose value is not allowed for its kind (the kinds caption_wrong / caption_unconfirmed allow only "" or
    null), or a ``caption`` entry without one. A mask or unclear_object entry without a ``sub`` key is not flagged."""
    by_id = {o["id"]: o for o in objects}
    out = []
    for e in items if isinstance(items, list) else []:
        if not isinstance(e, dict):
            out.append({"kind": None, "sub": None, "ids": [], "object_ids": [], "names": [], "quote": None, "why": None,
                        "valid": False, "flags": ["STRUCTURE"], "proposed": e})
            continue
        flags = []
        kind = e.get("kind").strip().lower() if isinstance(e.get("kind"), str) else e.get("kind")
        if kind not in PROBLEM_KINDS:
            flags.append("KIND_INVALID")
        sub = None
        if "sub" in e:
            sub = e["sub"].strip().lower() if isinstance(e["sub"], str) else e["sub"]
            allowed = PROBLEM_SUBS.get(kind, ("", None)) + ((None,) if kind == "unclear_object" else ())
            if kind in PROBLEM_KINDS and sub not in allowed:
                flags.append("SUB_INVALID")
        elif kind == "caption":
            flags.append("SUB_INVALID")
        raw = e.get("ids")
        ids = [] if raw in (None, []) else _id_list(raw)
        if ids is None:
            flags.append("IDS_INVALID")
            ids = []
        elif not ids:
            flags.append("NO_IDS")
        if any(i not in by_id for i in ids):
            flags.append("UNKNOWN_NUMBER")
        quote, why = e.get("quote"), e.get("why")
        if kind in CAPTION_KINDS and (not isinstance(quote, str) or not quote.strip()
                                      or _norm(_untag(quote)) not in _norm(_untag(caption))):
            flags.append("QUOTE_NOT_IN_CAPTION")
        if not (isinstance(why, str) and why.strip()):
            flags.append("WHY_MISSING")
        out.append({"kind": kind, "sub": sub, "ids": ids if ids or raw in (None, []) else raw,
                    "object_ids": [by_id[i]["object_id"] if i in by_id else None for i in ids],
                    "names": [object_names(by_id[i]) if i in by_id else None for i in ids],
                    "quote": quote, "why": why,
                    "valid": kind in PROBLEM_KINDS and bool(ids) and all(i in by_id for i in ids), "flags": flags})
    return out


def excludes(p: dict) -> bool:
    """Does a checked data problem keep its objects out of the questions? Valid entries only: unclear_object, and mask
    unless its sub is exactly "link" (a wrongly linked name may be used; a mask entry without a valid sub excludes)."""
    return bool(p.get("valid")) and (p.get("kind") == "unclear_object" or (p.get("kind") == "mask" and p.get("sub") != "link"))


def reported_objects(problems: list) -> set:
    """The listed numbers a response reported so that no question may use them (excludes)."""
    return {i for p in problems if excludes(p) for i in p["ids"]}


def direct_option(text, known: set, words_after: bool = False) -> tuple:
    """One option "<words:number>" -> ({text, phrase, ids}, None) or (None, why): NOT_TEXT, TAG_MALFORMED, NOT_ONE_TAG
    (an option is one tagged phrase and nothing else), UNKNOWN_NUMBER. words_after (config
    ``direct_option_words_after_tag``): the option is its first tag at its start and any words after it,
    "<the glazed jug:7> on the left"; text keeps them all. Those words may tag other listed objects they mention
    ("<the cushion:22> behind <the table:14>"): the option is the first tag's object, the later numbers only have to be
    known."""
    if not isinstance(text, str):
        return None, "NOT_TEXT"
    p = parse_tagged(text)
    if p["error"]:
        return None, "TAG_MALFORMED"
    clean, phrase = p["question"].strip(), p["spans"][0]["phrase"] if p["spans"] else None
    if words_after:
        if not p["spans"] or not (clean == phrase or clean.startswith(phrase + " ")):
            return None, "NOT_ONE_TAG"
    elif len(p["spans"]) != 1 or clean != phrase:
        return None, "NOT_ONE_TAG"
    ids = p["spans"][0]["ids"]
    if any(i not in known for sp in p["spans"] for i in sp["ids"]):
        return None, "UNKNOWN_NUMBER"
    return {"text": text.strip(), "phrase": p["spans"][0]["phrase"], "ids": ids}, None


def direct_steps(steps, known: set) -> tuple:
    """-> (steps [{from, to, relation}], (reason, detail) | None). STEPS_INVALID: no steps, a step that is not an
    object, or a from / to that is not a list of listed numbers; STEPS_NOT_CONNECTED: a step does not start from what
    the step before it found (its from is not within the earlier step's to)."""
    if not isinstance(steps, list) or not steps:
        return [], ("STEPS_INVALID", "no steps")
    out = []
    for k, st in enumerate(steps):
        if not isinstance(st, dict):
            return [], ("STEPS_INVALID", f"step {k + 1} is not an object")
        fr, to = _id_list(st.get("from")), _id_list(st.get("to"))
        if fr is None or to is None or not set(fr + to) <= known:
            return [], ("STEPS_INVALID", f"step {k + 1}: from / to {st.get('from')!r} -> {st.get('to')!r} are not "
                                         f"numbers of the object list")
        out.append({"from": fr, "to": to, "relation": st.get("relation")})
    for k in range(1, len(out)):
        if not set(out[k]["from"]) <= set(out[k - 1]["to"]):
            return out, ("STEPS_NOT_CONNECTED", f"step {k + 1} starts from {out[k]['from']}, step {k} found {out[k - 1]['to']}")
    return out, None


def direct_question(e, objects: list, caption: str, reported: set, words_after: bool = False) -> dict:
    """One entry of ``questions`` checked by the program (no model) -> a record with ``status`` kept or dropped and
    ``reasons`` (why it is dropped) / ``flags`` (recorded only). Duplicates and the yes / no guess come later.

    Every kind: kind from DIRECT_KINDS; the question's tags parse (parse_tagged; nested tags are flattened first,
    repair_tags, flag TAG_REPAIRED) and every number is listed; steps are valid and connect (direct_steps); a
    tagged, answer or option number that the same response reported so (``excludes``) -> USES_REPORTED_OBJECT
    (an object question's wrong option with such a number is only left out). relation / confidence outside their sets
    are flags (RELATION_LABEL_INVALID, CONFIDENCE_INVALID), as are NUMBER_IN_QUESTION, STEPS_MISS_ANSWER (object, multi:
    the last step does not find the answer), STEP_START_NOT_TAGGED, STEP_OBJECT_NOT_TAGGED.
    object: the answer's ids are listed and not tagged in the question (program_check, ANSWER_NAMED_IN_QUESTION; its
    other flags are recorded). Wrong options: each one tag of listed objects, not the answer, not tagged in the
    question, no object twice; the others are left out with a flag WRONG_OPTION_<why>. 2 to 4 valid ones -> forms
    ["open", "single"]; otherwise ["open"] and the flag NO_SINGLE_FORM:<n valid>.
    multi: correct_options and wrong_options, each one tag, MIN_MULTI to MAX_MULTI in all, at least one of each, no
    object twice, none tagged in the question; otherwise dropped. forms ["multi"].
    yes_no: answer yes or no (case and spaces ignored); a question that starts with what / who / ... or does not end
    with "?" gets the flag NOT_A_YES_NO_QUESTION. forms ["yes_no"].
    ``description`` (trimmed, lower-cased; None when absent) and ``correction`` (a string, else None) are kept; a
    description other than kept / corrected -> flag DESCRIPTION_INVALID, corrected without a non-empty correction ->
    flag CORRECTION_MISSING (flags only)."""
    object_ids = {o["id"]: o["object_id"] for o in objects}
    known = set(object_ids)
    oid = lambda ids: [object_ids.get(i) for i in ids]
    rec = {"kind": None, "forms": [], "n_steps": 0, "steps": [], "question": None, "tagged_question": None, "spans": [],
           "object_count": None, "answer": None, "correct_options": None, "wrong_options": None, "relation": None,
           "confidence": None, "description": None, "correction": None, "status": "dropped", "reasons": [], "flags": [],
           "proposed": e}
    if not isinstance(e, dict):
        rec["reasons"] = ["STRUCTURE"]
        return rec
    if "description" in e:                   # kept / corrected, a corrected one with its correction
        d = e["description"]
        rec["description"] = d.strip().lower() if isinstance(d, str) else d
        rec["correction"] = e.get("correction") if isinstance(e.get("correction"), str) else None
        if rec["description"] not in DESCRIPTIONS:
            rec["flags"].append("DESCRIPTION_INVALID")
        elif rec["description"] == "corrected" and not (rec["correction"] or "").strip():
            rec["flags"].append("CORRECTION_MISSING")
    kind = e.get("kind").strip().lower() if isinstance(e.get("kind"), str) else e.get("kind")
    rec["kind"] = kind
    reasons, flags = rec["reasons"], rec["flags"]
    if kind not in DIRECT_KINDS:
        reasons.append("KIND_INVALID")
        return rec
    rec["forms"] = ["open"] if kind == "object" else [kind]
    rec["relation"] = relation_kinds(e.get("relation"))
    if rec["relation"] is None:
        flags.append("RELATION_LABEL_INVALID")
    conf = _level(e.get("confidence"))
    rec["confidence"] = conf if conf in LEVELS else None
    if rec["confidence"] is None:
        flags.append("CONFIDENCE_INVALID")
    steps, serr = direct_steps(e.get("steps"), known)
    rec["steps"], rec["n_steps"] = steps, len(steps)
    if serr:
        reasons.append(serr[0])
        rec["steps_error"] = serr[1]
        if not steps:
            rec["steps"] = e.get("steps")
    ans = e.get("answer") if isinstance(e.get("answer"), dict) else {}
    qtext = e.get("question")
    fixed = repair_tags(qtext, ans.get("ids") if kind == "object" else None, e.get("steps"))
    if fixed != qtext:
        rec["question_as_written"], qtext = qtext, fixed
        flags.append("TAG_REPAIRED")
    p = parse_tagged(qtext)
    rec["tagged_question"] = qtext
    if p["error"]:
        reasons.append("TAG_MALFORMED")
        rec["tag_error"] = p["error"]
        return rec
    tagged = {i for s in p["spans"] for i in s["ids"]}
    rec.update({"question": p["question"], "spans": [{**s, "object_ids": oid(s["ids"])} for s in p["spans"]],
                "object_count": len(tagged)})
    if tagged - known:
        reasons.append("UNKNOWN_NUMBER")
        return rec
    used = set(tagged)                       # every number the question, its answer and its options use
    if kind == "object":
        fq, _ = from_tagged(normalize_question({"direction": "forward", "question": qtext, "answer": e.get("answer"),
                                                "confidence": 1.0}), object_ids)
        fq = normalize_question(fq)
        chk = program_check(fq, None, caption, known)
        if not chk["reviewable"]:
            reasons.append("ANSWER_INVALID" if chk["flags"][0]["code"] == "STRUCTURE" else chk["flags"][0]["code"])
            return rec
        codes = [f["code"] for f in chk["flags"] if f["code"] != "QUOTE_NOT_IN_CAPTION"]
        if "ANSWER_NAMED_IN_QUESTION" in codes:
            reasons.append("ANSWER_NAMED_IN_QUESTION")
        flags += [c for c in codes if c != "ANSWER_NAMED_IN_QUESTION"]
        a_ids = fq["answer"]["ids"]
        rec["answer"] = {"phrase": fq["answer"]["phrase"], "ids": a_ids, "object_ids": oid(a_ids)}
        used |= set(a_ids)
        wo = e.get("wrong_options")
        if wo is not None and not isinstance(wo, list):
            flags.append("WRONG_OPTIONS_NOT_A_LIST")
        valid, taken = [], set(a_ids)
        for text in wo if isinstance(wo, list) else []:
            o, why = direct_option(text, known, words_after)
            if o is None:
                pass
            elif set(o["ids"]) & set(a_ids):
                why = "IS_ANSWER"
            elif set(o["ids"]) & taken:
                why = "REPEATED"
            elif set(o["ids"]) & tagged:
                why = "NAMED_IN_QUESTION"
            elif set(o["ids"]) & reported:
                why = "REPORTED_OBJECT"
            if why:
                flags.append(f"WRONG_OPTION_{why}")
                continue
            taken |= set(o["ids"])
            valid.append({**o, "object_ids": oid(o["ids"])})
        rec["wrong_options"] = valid
        if MIN_SINGLE_WRONG <= len(valid) <= MAX_SINGLE_WRONG:
            rec["forms"] = ["open", "single"]
        else:
            flags.append(f"NO_SINGLE_FORM:{len(valid)}")
        if steps and not serr and sorted(steps[-1]["to"]) != sorted(a_ids):
            flags.append("STEPS_MISS_ANSWER")
    elif kind == "multi":
        co, wo = e.get("correct_options"), e.get("wrong_options")
        if not isinstance(co, list) or not isinstance(wo, list):
            reasons.append("MULTI_OPTIONS_NOT_LISTS")
            return rec
        opts = {"correct": [], "wrong": []}
        for side, lst in (("correct", co), ("wrong", wo)):
            for text in lst:
                o, why = direct_option(text, known, words_after)
                if o is None:
                    reasons.append(f"MULTI_OPTION_{why}")
                    continue
                opts[side].append({**o, "object_ids": oid(o["ids"])})
        rec["correct_options"], rec["wrong_options"] = opts["correct"], opts["wrong"]
        if any(r.startswith("MULTI_OPTION_") for r in reasons):
            return rec
        allo = opts["correct"] + opts["wrong"]
        if not MIN_MULTI <= len(allo) <= MAX_MULTI:
            reasons.append(f"MULTI_OPTIONS_COUNT:{len(allo)}")
        if not opts["correct"]:
            reasons.append("MULTI_NO_CORRECT_OPTION")
        if not opts["wrong"]:
            reasons.append("MULTI_NO_WRONG_OPTION")
        ids = [i for o in allo for i in o["ids"]]
        if len(set(ids)) != len(ids):
            reasons.append("MULTI_OPTION_REPEATED")
        if set(ids) & tagged:
            reasons.append("MULTI_OPTION_NAMED_IN_QUESTION")
        used |= set(ids)
        if steps and not serr and sorted(steps[-1]["to"]) != sorted(i for o in opts["correct"] for i in o["ids"]):
            flags.append("STEPS_MISS_ANSWER")
    else:                                    # yes_no
        a = e.get("answer").strip().lower() if isinstance(e.get("answer"), str) else e.get("answer")
        if a not in ("yes", "no"):
            reasons.append("ANSWER_INVALID")
        else:
            rec["answer"] = a
        if _WH.match(p["question"]) or not p["question"].rstrip().endswith("?"):
            flags.append("NOT_A_YES_NO_QUESTION")
    if kind != "object" and NUMBER_IN_TEXT.search(p["question"]):
        flags.append("NUMBER_IN_QUESTION")
    if steps and not serr:
        if not set(steps[0]["from"]) <= tagged:
            flags.append("STEP_START_NOT_TAGGED")
        answer_side = used - tagged          # the answer and the options are not tagged in the question
        if {i for st in steps for i in st["from"] + st["to"]} - tagged - answer_side:
            flags.append("STEP_OBJECT_NOT_TAGGED")
    if used & reported:
        reasons.append("USES_REPORTED_OBJECT")
    if not reasons:
        rec["status"] = "kept"
    return rec


def direct_questions(items, objects: list, caption: str, reported: set, words_after: bool = False) -> list:
    """Every entry of ``questions`` -> a record (direct_question) with its id d1, d2, ... in output order.
    Duplicates inside the image: a kept question with the same kind and the same clean text (case, spaces and the final
    "?" ignored, _textkey) as an earlier kept one becomes ``duplicate`` (DUPLICATE_OF:<id>)."""
    out, seen = [], {}
    for n, e in enumerate(items if isinstance(items, list) else [], 1):
        rec = {"id": f"d{n}", **direct_question(e, objects, caption, reported, words_after)}
        if rec["status"] == "kept":
            k = (rec["kind"], _textkey(rec["question"]))
            if k in seen:
                rec["status"], rec["reasons"] = "duplicate", [f"DUPLICATE_OF:{seen[k]}"]
            else:
                seen[k] = rec["id"]
        out.append(rec)
    return out


class ScenePipeline:
    def __init__(self, cfg: dict, reviewer: Role):
        self.cfg, self.reviewer = cfg, reviewer
        self.question_tags = bool(cfg.get("question_tags", False))
        self.review_marks = cfg.get("review_marks", True) is not False
        self.review_all_masks = bool(cfg.get("review_all_masks", False))
        self.marks_layout = cfg.get("marks_layout") or "reference"
        if self.marks_layout not in marks.LAYOUTS:
            raise ValueError(f"marks_layout must be one of {marks.LAYOUTS}; got {self.marks_layout!r}")
        self.yes_no_guess = bool(cfg.get("yes_no_guess", False))     # drop what is guessed, surely and rightly, from the words alone
        if self.yes_no_guess and not cfg.get("guesser"):
            raise ValueError("yes_no_guess needs a guesser role")
        self.guesser = Role("guesser", cfg["guesser"]) if self.yes_no_guess else None
        self.direct_prompts = (cfg.get("direct_system_prompt"), cfg.get("direct_user_prompt"))
        self.direct_option_words_after = bool(cfg.get("direct_option_words_after_tag", False))
        mt = cfg.get("direct_min_things")
        self.direct_min_things = 2 if mt is None else int(mt)
        if not cfg.get("direct"):
            raise ValueError("this engine runs direct mode only: set direct: true")
        if not self.question_tags or not all(self.direct_prompts):
            raise ValueError("direct needs question_tags: true, direct_system_prompt and direct_user_prompt")
        if self.direct_min_things < 0:
            raise ValueError(f"direct_min_things must be >= 0; got {self.direct_min_things}")

    def inputs(self, root: Path, dataset: str, scene: dict) -> dict:
        t = tags.build(scene, all_masks=self.review_all_masks)
        img_p = Path(root) / scene["image"]["local_path"]
        sig = t["tags_version"] + ":" + ",".join(o["object_id"] for o in t["objects"])
        out_dir = Path(root) / "data" / "cache" / dataset / "marks" / str(scene["image"]["image_id"])
        if self.review_all_masks:       # every mask numbered and drawn: its own marked images
            sig += ";all_masks"
            out_dir = out_dir.with_name(out_dir.name + "__all")
        if self.marks_layout != "reference":     # its own signature and folder: reference images are never reused
            sig += ";layout:" + self.marks_layout
            out_dir = out_dir.with_name(out_dir.name + "__" + self.marks_layout)
        is_thing = {o["id"]: o["is_thing"] is not False for o in t["objects"]}      # unknown counts as an object
        drawn = marks.ensure(out_dir, img_p, t["masks"], sig, is_thing, self.marks_layout)
        labels = Counter(o.get("label") for o in scene.get("objects") or [] if (o.get("mask") or {}).get("counts"))
        return {**t, "image_key": str(scene["image"]["image_id"]), "image_path": img_p, "marks": drawn,
                "label_counts": dict(labels)}

    def run(self, ctx, root: Path, dataset: str, scene: dict) -> dict:
        inp, log = self.inputs(root, dataset, scene), CallLog()
        trace = {"trace_schema": TRACE_SCHEMA, "scene_id": scene["scene_id"], "image_key": inp["image_key"],
                 "image_path": str(inp["image_path"]),
                 "inputs": {k: inp[k] for k in ("tags_version", "caption", "tagged_caption", "objects", "phrases", "stats")}
                 | {"marks": {"layers": inp["marks"]["layers"], "files": [f["path"] for f in inp["marks"]["files"]],
                              "marks_version": inp["marks"]["marks_version"]}
                              | ({"marks_layout": self.marks_layout} if self.marks_layout != "reference" else {})},
                 "write": {"skipped": "direct"}, "questions": [], "call_log": log.rows,
                 "direct": True, "direct_questions": [], "data_problems": []}
        if self.review_all_masks:
            trace["review_all_masks"] = True
        if len(inp["objects"]) < self.direct_min_things:
            trace["direct_skipped"] = "few_objects"     # no model call
            return trace
        self.direct_call(ctx, inp, log, trace)
        return trace

    def guess_rows(self, ctx, rows: list, idkey: str, log: CallLog) -> list:
        """yes_no_guess: a text-only model guesses each kept yes / no row from its clean words (``question``), one call
        per question, no image. Guessed rightly (``answer``) and surely -> status ``guessable`` (kept in the file with
        its guess). A call without a valid answer drops nothing: flag GUESS_FAILED. -> the gateway call records."""
        system = [{"type": "text", "text": load_prompt(GUESS_PROMPT).strip()}]
        out = []
        for r in rows:
            if r["status"] != "kept":
                continue
            got, err, calls = call_json(ctx, self.guesser, GUESS_PROMPT, "Question: " + r["question"], system, GUESS_OUTPUT,
                                        log, f"guess:{r[idkey]}")
            out += calls
            if err or not isinstance(got, dict) or got.get("guess") not in ("yes", "no") or not isinstance(got.get("sure"), bool):
                r["flags"].append("GUESS_FAILED")
                continue
            r["guess"] = {"guess": got["guess"], "sure": got["sure"]}
            if got["sure"] and got["guess"] == r["answer"]:
                r["status"] = "guessable"
        return out

    def direct_request(self, inp: dict) -> tuple:
        """(system text, user text, request blocks) of an image's one call: the system prompt, the original image, the
        marked images (review_marks: false leaves the original only); the system prompt and the last image are cache
        breakpoints. The user text follows the blocks."""
        system = load_prompt(self.direct_prompts[0]).strip()
        drawn = inp["marks"] if self.review_marks else {"files": []}
        blocks = [{"type": "text", "text": system}] + marks.blocks(inp["image_path"], drawn)
        blocks[0]["cache_breakpoint"] = True
        blocks[-1]["cache_breakpoint"] = True
        user = fill(load_prompt(self.direct_prompts[1]).strip(), IMAGE_KEY=inp["image_key"],
                    OBJECT_LIST=tags.object_list_text(inp["objects"]), TAGGED_CAPTION=inp["tagged_caption"])
        return system, user, blocks

    def direct_call(self, ctx, inp: dict, log: CallLog, trace: dict) -> None:
        """The image's one reviewer-role call, then the program checks of its data problems and questions
        (direct_problems, direct_questions), then (yes_no_guess) the text-only guess of each kept yes / no question.
        A response that is not valid JSON after the one re-ask is the image's error (``direct_call.error``)."""
        system, user, blocks = self.direct_request(inp)
        parsed, err, calls = call_json(ctx, self.reviewer_for(inp["image_key"]), self.direct_prompts[0], user, blocks,
                                       DIRECT_OUTPUT, log, "direct")
        trace["direct_call"] = {"system_prompt": self.direct_prompts[0], "user_prompt": self.direct_prompts[1],
                                "system": system, "user": user, "images": [b.get("text") or b.get("path") for b in blocks[1:]],
                                "raw": log.rows[-1]["raw_response"], "parsed": parsed, "error": err, "calls": calls}
        if parsed is None:
            return
        trace["data_problems"] = direct_problems(parsed.get("data_problems", []), inp["objects"], inp["caption"])
        trace["direct_questions"] = direct_questions(parsed.get("questions"), inp["objects"], inp["caption"],
                                                     reported_objects(trace["data_problems"]),
                                                     self.direct_option_words_after)
        if self.yes_no_guess:
            trace["direct_guess_calls"] = self.guess_rows(
                ctx, [q for q in trace["direct_questions"] if q["kind"] == "yes_no"], "id", log)

    def reviewer_for(self, image_key: str) -> Role:
        """The reviewer role for one image: ``{image_key}`` in the reviewer's ``prompt_cache_key`` (e.g.
        "capqa-{image_key}") becomes the image key; without the placeholder the role is used as configured."""
        key = self.reviewer.cfg.get("prompt_cache_key")
        if not key or "{image_key}" not in str(key):
            return self.reviewer
        return Role(self.reviewer.name, {**self.reviewer.cfg, "prompt_cache_key": str(key).replace("{image_key}", image_key)})
