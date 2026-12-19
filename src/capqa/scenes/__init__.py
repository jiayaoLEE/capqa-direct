"""Scene records: one image plus its source annotations, as plain data (one JSON line per image).

    scene_id        "<dataset>:<config>:<split>:<image_id>"
    source          {dataset, config, split, version, source_file, extra_ids}
    image           {image_id, width, height, local_path (relative to the project root), extra}
    objects         [{object_id, label, bbox_xywh, mask (COCO RLE) | None, mask_source, attributes, source_object_id,
                      is_thing, source_extra}]
    relations       [{subject_id, predicate, object_id, source}]   (empty for the caption dataset)
    texts           [{kind, text, answer, spans: [{char_span, text, object_ids, ...}], source_id, ...}]
    fields_present  sorted list of the field names the record carries
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from ..util import read_jsonl

TEXT_KINDS = ("qa", "caption", "referring")


def scene_id(dataset: str, config: str, split: str, image_id: str) -> str:
    return f"{dataset}:{config}:{split}:{image_id}"


def fields_present(scene: dict) -> list:
    f = set()
    objs = scene.get("objects") or []
    if objs:
        f.add("objects")
    if any(o.get("mask") for o in objs):
        f.add("objects.mask")
    if any(o.get("attributes") for o in objs):
        f.add("objects.attributes")
    if scene.get("relations"):
        f.add("relations")
    for t in scene.get("texts") or []:
        f.add(f"texts.{t['kind']}")
        if t.get("spans"):
            f.add("texts.spans")
        if t.get("program") is not None:
            f.add("texts.program")
    if (scene.get("image") or {}).get("extra"):
        f.add("image.extra")
    return sorted(f)


def validate_scene(s: dict) -> list:
    """-> list of error strings (empty = valid)."""
    err = []
    for k in ("scene_id", "source", "image", "objects", "relations", "texts", "fields_present"):
        if k not in s:
            err.append(f"missing {k}")
    if err:
        return err
    src = s["source"]
    for k in ("dataset", "config", "split", "version"):
        if not src.get(k):
            err.append(f"source.{k} empty")
    img = s["image"]
    for k in ("image_id", "width", "height", "local_path"):
        if img.get(k) in (None, ""):
            err.append(f"image.{k} empty")
    if not err and s["scene_id"] != scene_id(src["dataset"], src["config"], src["split"], str(img["image_id"])):
        err.append("scene_id does not match source + image_id")
    if img.get("extra") is not None and not isinstance(img["extra"], dict):
        err.append("image.extra must be a mapping")
    ids = set()
    for o in s["objects"]:
        oid = o.get("object_id")
        if not oid or oid in ids:
            err.append(f"object_id missing or duplicate: {oid!r}")
        ids.add(oid)
        b = o.get("bbox_xywh")
        if not (isinstance(b, list) and len(b) == 4 and b[2] > 0 and b[3] > 0):
            err.append(f"{oid}: bad bbox_xywh {b!r}")
        if not o.get("label"):
            err.append(f"{oid}: empty label")
        m = o.get("mask")
        if m is not None and not (isinstance(m, dict) and "size" in m and "counts" in m):
            err.append(f"{oid}: mask must be COCO RLE {{size, counts}} or null")
    for r in s["relations"]:
        if r.get("subject_id") not in ids or r.get("object_id") not in ids:
            err.append(f"relation refers to unknown object: {r}")
    for t in s["texts"]:
        if t.get("kind") not in TEXT_KINDS:
            err.append(f"bad text kind {t.get('kind')!r}")
        for sp in t.get("spans") or []:
            for oid in sp.get("object_ids") or []:
                if oid not in ids:
                    err.append(f"text span refers to unknown object {oid}")
    if s["fields_present"] != fields_present(s):
        err.append("fields_present does not match content")
    return err


def load_scenes(path: Path) -> Iterator[dict]:
    yield from read_jsonl(path)
