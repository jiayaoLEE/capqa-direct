"""The caption with its object phrases tagged: ``<A boy:1> is walking on <the road:2>. <He:1> is happy.``

Source: the scene record's caption spans (ConCor: every phrase the dataset links to one or more masks, pronouns
included when the dataset links them). Nothing is inferred here: a pronoun the dataset did not link stays untagged
and is counted in ``stats.unlinked_pronouns``.

- Numbers are 1..n in the order the objects are first mentioned in the caption; they are valid inside one image only.
  Only objects the caption mentions get a number.
- A phrase linked to several masks ("two men") carries all their numbers: ``<two men:3,4>``.
- Spans inside another span are nested: ``<a man holding <an umbrella:2>:1>``. Spans that cross are not tagged
  (``stats.crossing_spans``).
"""
from __future__ import annotations

import re

TAGS_VERSION = "capqa_tags.v1"
PRONOUNS = {"he", "she", "it", "they", "him", "her", "his", "hers", "its", "their", "theirs", "them", "himself",
            "herself", "itself", "themselves", "who", "whom", "whose", "which", "that", "one", "ones", "both", "each"}
_PERSONAL = re.compile(r"\b(he|she|it|they|him|her|his|its|their|them|himself|herself|itself|themselves)\b", re.I)


def decode_mask(mask: dict):
    """COCO RLE {size, counts} -> bool array (H, W)."""
    from pycocotools import mask as mu

    c = mask["counts"]
    return mu.decode({"size": mask["size"], "counts": c.encode() if isinstance(c, str) else c}).astype(bool)


def caption_of(scene: dict) -> dict | None:
    caps = [t for t in scene.get("texts") or [] if t.get("kind") == "caption" and isinstance(t.get("text"), str)
            and t["text"].strip()]
    return caps[0] if caps else None


def phrases_of(caption: dict, has_mask: set) -> tuple:
    """-> ([{start, end, text, object_ids}] sorted by position, n spans dropped). One entry per character range; a
    range the record lists once per object is merged. Objects without a mask are dropped from a phrase."""
    by_range, dropped = {}, 0
    for sp in caption.get("spans") or []:
        cs = sp.get("char_span") or []
        ids = [o for o in sp.get("object_ids") or [] if o in has_mask]
        if len(cs) != 2 or not ids or caption["text"][cs[0]:cs[1]] != sp.get("text"):
            dropped += 1
            continue
        ph = by_range.setdefault((int(cs[0]), int(cs[1])), {"start": int(cs[0]), "end": int(cs[1]), "text": sp["text"],
                                                             "object_ids": []})
        ph["object_ids"] += [o for o in ids if o not in ph["object_ids"]]
    return sorted(by_range.values(), key=lambda p: (p["start"], -p["end"])), dropped


def readable_label(label) -> str:
    """PanCap / COCO panoptic label -> words: "wall-other-merged" -> "wall", "floor-wood" -> "floor wood"."""
    parts = [p for p in str(label or "").split("-") if p not in ("merged", "other", "stuff")]
    return " ".join(parts) or str(label)


def build(scene: dict, all_masks: bool = False) -> dict:
    """-> {tags_version, caption, tagged_caption, objects, phrases, masks, stats}.

    all_masks (config ``review_all_masks``): after the caption's objects, every other object of the scene with a mask
    gets the next number, in scene order, with ``in_caption: False`` and no phrases; the object list names it by its
    dataset label. The caption's numbers do not change.

    objects: [{id, object_id, label, phrases: [caption phrases of this object alone, pronouns left out],
               group_phrases: [phrases it shares with other objects], mentions: n}]
    phrases: [{start, end, text, ids}] the tagged phrases in caption order
    masks:   {id: bool array}, never written to a trace"""
    cap = caption_of(scene)
    by_obj = {o["object_id"]: o for o in scene.get("objects") or [] if (o.get("mask") or {}).get("counts")}
    if cap is None:
        return {"tags_version": TAGS_VERSION, "caption": "", "tagged_caption": "", "objects": [], "phrases": [],
                "masks": {}, "stats": {"n_objects_scene": len(scene.get("objects") or []), "n_tagged_objects": 0}}
    text = cap["text"]
    phrases, dropped = phrases_of(cap, set(by_obj))
    kept, crossing = [], 0
    for p in phrases:          # nested is fine, crossing is not
        if any(q["start"] < p["start"] < q["end"] < p["end"] for q in kept):
            crossing += 1
            continue
        kept.append(p)
    number, objects = {}, []
    for p in kept:
        for oid in p["object_ids"]:
            if oid not in number:
                number[oid] = len(number) + 1
                objects.append({"id": number[oid], "object_id": oid, "label": by_obj[oid].get("label"),
                                "is_thing": by_obj[oid].get("is_thing"), "phrases": [],
                                "group_phrases": [], "mentions": 0})
        p["ids"] = [number[o] for o in p["object_ids"]]
        for oid in p["object_ids"]:
            o = objects[number[oid] - 1]
            o["mentions"] += 1
            lst = o["phrases"] if len(p["ids"]) == 1 else o["group_phrases"]
            if p["text"].lower() not in PRONOUNS and p["text"].lower() not in [x.lower() for x in lst]:
                lst.append(p["text"])
    opens, closes = {}, {}
    for p in kept:
        opens.setdefault(p["start"], []).append(p)
        closes.setdefault(p["end"], []).append(p)
    out = []
    for i in range(len(text) + 1):
        for p in sorted(closes.get(i, []), key=lambda q: -q["start"]):       # inner closes first
            out.append(":" + ",".join(str(n) for n in p["ids"]) + ">")
        out += ["<"] * len(opens.get(i, []))
        if i < len(text):
            out.append(text[i])
    covered = [(p["start"], p["end"]) for p in kept]
    unlinked = [m.group(0) for m in _PERSONAL.finditer(text) if not any(a <= m.start() < b for a, b in covered)]
    n_tagged = len(objects)
    if all_masks:
        for oid, o in by_obj.items():
            if oid not in number:
                number[oid] = len(number) + 1
                objects.append({"id": number[oid], "object_id": oid, "label": o.get("label"), "is_thing": o.get("is_thing"),
                                "phrases": [], "group_phrases": [], "mentions": 0, "in_caption": False})
    masks = {o["id"]: decode_mask(by_obj[o["object_id"]]["mask"]) for o in objects}
    return {"tags_version": TAGS_VERSION, "caption": text, "tagged_caption": "".join(out), "objects": objects,
            "phrases": [{k: p[k] for k in ("start", "end", "text", "ids")} for p in kept], "masks": masks,
            "stats": {"n_objects_scene": len(scene.get("objects") or []), "n_tagged_objects": n_tagged,
                      "n_untagged_objects": len(by_obj) - n_tagged,
                      **({"n_listed_objects": len(objects)} if all_masks else {}), "n_phrases": len(kept),
                      "n_group_phrases": sum(len(p["ids"]) > 1 for p in kept),
                      "n_pronoun_phrases": sum(p["text"].lower() in PRONOUNS for p in kept),
                      "unlinked_pronouns": unlinked, "spans_dropped": dropped, "crossing_spans": crossing}}


def object_list_text(objects: list) -> str:
    """One line per number with the caption's phrases for it: ``1: A boy / the child``."""
    lines = []
    for o in objects:
        if o.get("in_caption") is False:       # all_masks: an object the caption does not mention
            lines.append(f"{o['id']}: {readable_label(o.get('label'))}   [not in the caption; dataset label]")
            continue
        names = o["phrases"] or o["group_phrases"]
        note = "" if o["phrases"] or not o["group_phrases"] else "   [only named as part of a group]"
        lines.append(f"{o['id']}: {' / '.join(names) or '(only a pronoun)'}{note}")
    return "\n".join(lines)
