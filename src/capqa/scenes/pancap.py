"""ConCor-1-Data ``coconut_pancap`` (train split) as scene records, one scene per image.

Source: the Hugging Face dataset ``UWGZQ/ConCor-1-Data`` at revision ``7854c217c692d449558c8431e1cbc31c61f386b7``,
file ``train/coconut_pancap.parquet`` (one row per image: image_key, image_id, height, width, caption, groups_json,
masks_json, segments_json). Objects come from ``masks_json``; the label of a mask is ``segments_json.category_name``
of the same id, and whether it is a thing (an object) or stuff (a background region) comes from the COCO panoptic
category list (``panoptic_train2017.json``, same category ids). Images are the COCO train2017 files, fetched from
``http://images.cocodataset.org/train2017/<image_id>.jpg`` (or copied from a local folder named in
``local_image_sources``).

Raw ids are row-scoped, ``r<row_index>:<instance_id>``; object ids are ``r<row_index>_<instance_id>``. The masks of an
image go through ``merge_masks`` (masks by area, largest first; a mask joins an already kept representative only if
its IoU with that representative is >= 0.9, or >= 0.7 when both carry the same caption phrase; never through another
member). The caption is kept verbatim in ``texts`` with the dataset's phrase spans (``char_span``, ``object_ids``).
"""
from __future__ import annotations

import json
import re
import shutil
import urllib.request
from collections import defaultdict
from pathlib import Path

from . import fields_present, scene_id

REPO = "UWGZQ/ConCor-1-Data"
REVISION = "7854c217c692d449558c8431e1cbc31c61f386b7"
PARQUET_URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/train/coconut_pancap.parquet"
PANOPTIC_ZIP_URL = "http://images.cocodataset.org/annotations/panoptic_annotations_trainval2017.zip"
PANOPTIC_MEMBER = "annotations/panoptic_train2017.json"
IOU_MERGE, IOU_FLAG, IOU_MERGE_SAME_NAME = 0.9, 0.5, 0.7
DEDUP_RULE = "greedy_representative_iou_v2"     # recorded in each scene's image.extra.dedup
_ART = re.compile(r"^(a|an|the|this|that|these|those|some|his|her|their|its|my|your|our|one|two|three|four|five|several|many)\s+", re.I)


def phrase_key(phrase) -> str | None:
    """Comparable form of a caption phrase: lower-case, leading article / number removed, trailing 's' dropped per
    word. "The man" ~ "a man" ~ "men"; "white cap" != "cap"."""
    if not phrase or not str(phrase).strip():
        return None
    t = _ART.sub("", str(phrase).strip().lower())
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return " ".join(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in t.split()) or None


def _rle(m: dict):
    """masks_json entry -> COCO RLE with str counts (handles compressed RLE and polygon forms)."""
    from pycocotools import mask as mu

    size = [int(v) for v in m["size"]]
    if "counts" in m:
        c = m["counts"]
        return {"size": size, "counts": c if isinstance(c, str) else c.decode()}
    polys = m.get("polygon") or m.get("polygons") or []
    polys = [[float(v) for v in p] for p in polys if len(p) >= 6]
    if not polys:
        return None
    r = mu.merge(mu.frPyObjects(polys, size[0], size[1]))
    return {"size": size, "counts": r["counts"].decode()}


def _enc(rle):
    return {"size": rle["size"], "counts": rle["counts"].encode()}


def merge_masks(members: list, iou_merge: float = IOU_MERGE, iou_flag: float = IOU_FLAG,
                iou_merge_same_name: float = IOU_MERGE_SAME_NAME) -> tuple:
    """Greedy, non-transitive merge of an image's masks.

    A mask joins an already kept representative when IoU >= iou_merge, or when both carry the same caption phrase
    (phrase_key) and IoU >= iou_merge_same_name. Never through another member. Kept pairs with
    iou_flag <= IoU < iou_merge are reported as uncertain.
    members: [{raw_id, row_index, instance_id, rle, phrase?, ...}] (any extra keys are kept).
    -> (objects, uncertain_pairs). objects = [{representative: member, members: [member + iou + merge_rule], area,
    bbox, names, name_conflict}]; uncertain_pairs = [(rep_a_raw_id, rep_b_raw_id, iou)]."""
    from pycocotools import mask as mu

    if not members:
        return [], []
    rles = [_enc(m["rle"]) for m in members]
    areas = [float(a) for a in mu.area(rles)]
    order = sorted(range(len(members)), key=lambda i: (-areas[i], members[i]["raw_id"]))
    iou = mu.iou(rles, rles, [0] * len(rles)) if len(rles) > 1 else [[1.0]]
    kept = []   # indices of representatives
    groups = defaultdict(list)
    keys = [phrase_key(m.get("phrase")) for m in members]
    for i in order:
        home, rule = None, None
        for k in kept:   # IoU against the representative itself only (no chaining)
            v = float(iou[i][k])
            if v >= iou_merge:
                home, rule = k, "iou"
                break
            if keys[i] is not None and keys[i] == keys[k] and v >= iou_merge_same_name:
                home, rule = k, "same_name"
                break
        if home is None:
            kept.append(i)
            groups[i].append((i, 1.0, "representative"))
        else:
            groups[home].append((i, float(iou[i][home]), rule))
    objects = []
    for k in kept:
        box = [float(v) for v in mu.toBbox(rles[k])]
        mem = [{**{kk: vv for kk, vv in members[i].items() if kk != "rle"}, "iou_to_representative": round(v, 4),
                "merge_rule": r} for i, v, r in groups[k]]
        names = []
        for m in mem:
            ph = (m.get("phrase") or "").strip()
            if ph and ph.lower() not in [n.lower() for n in names]:
                names.append(ph)
        nkeys = {phrase_key(n) for n in names} - {None}
        objects.append({"representative": members[k], "members": mem, "area": areas[k], "bbox_xywh": box,
                        "names": names, "name_conflict": len(nkeys) > 1})
    uncertain = []
    for a in range(len(kept)):
        for b in range(a + 1, len(kept)):
            v = float(iou[kept[a]][kept[b]])
            if iou_flag <= v < iou_merge:
                uncertain.append((members[kept[a]]["raw_id"], members[kept[b]]["raw_id"], round(v, 4)))
    for o in objects:   # every member is within its rule's threshold of the representative
        for m in o["members"]:
            thr = iou_merge_same_name if m["merge_rule"] == "same_name" else (iou_merge if m["merge_rule"] == "iou" else 1.0)
            assert m["iou_to_representative"] >= thr - 1e-9, (o["representative"]["raw_id"], m)
    return objects, uncertain


class CoconutPancapBuilder:
    dataset, config, split = "concor_coconut_pancap", "coconut_pancap", "train"
    source_version = "hf:UWGZQ/ConCor-1-Data@7854c217"
    DEFAULT_INPUTS = {"parquet": "data/raw/coconut_pancap.parquet", "coco_panoptic": "data/raw/panoptic_train2017.json"}
    COMMON_INPUTS = {
        "image_url_base": "http://images.cocodataset.org/",
        "local_image_sources": [],          # folders (relative to the root) searched for <image_key> before downloading
        "iou_merge": IOU_MERGE, "iou_flag": IOU_FLAG, "iou_merge_same_name": IOU_MERGE_SAME_NAME,
    }

    def __init__(self, root: Path, inputs: dict):
        self.root = Path(root)
        self.inputs = {**self.COMMON_INPUTS, **self.DEFAULT_INPUTS, **(inputs or {})}
        self.parquet = self.root / self.inputs["parquet"]
        self._isthing = {}

    @staticmethod
    def image_id_of(image_key: str) -> str:
        return Path(image_key).stem

    def population(self) -> list:
        import pyarrow.parquet as pq

        t = pq.read_table(self.parquet, columns=["image_key"])
        keys = set(t.column("image_key").to_pylist())
        ids = sorted({self.image_id_of(k) for k in keys})
        if len(ids) != len(keys):
            raise ValueError(f"{self.parquet}: image_key stems are not unique ({len(keys)} keys, {len(ids)} stems)")
        return ids

    def _rows(self, wanted: set) -> dict:
        """-> {image_id: [row, ...]} with row["_row"] = parquet row index (rows in file order)."""
        import pyarrow.parquet as pq

        cols = ["image_key", "image_id", "height", "width", "caption", "groups_json", "masks_json", "segments_json"]
        out = defaultdict(list)
        f = pq.ParquetFile(self.parquet)
        row = 0
        for b in f.iter_batches(batch_size=2048, columns=cols):
            keys = b.column("image_key").to_pylist()
            hit = [i for i, k in enumerate(keys) if self.image_id_of(k) in wanted]
            if hit:
                recs = b.take(hit).to_pylist()
                for i, r in zip(hit, recs):
                    r["_row"] = row + i
                    out[self.image_id_of(r["image_key"])].append(r)
            row += b.num_rows
        return out

    def _image(self, key: str, image_dir: Path, stats: dict) -> Path | None:
        name = Path(key).name
        dst = image_dir / name
        if dst.exists():
            stats["images_cached"] += 1
            return dst
        image_dir.mkdir(parents=True, exist_ok=True)
        for src_dir in self.inputs.get("local_image_sources") or []:
            for cand in (self.root / src_dir / key, self.root / src_dir / name):
                if cand.exists():
                    shutil.copyfile(cand, dst)
                    stats["images_copied"] += 1
                    return dst
        url = self.inputs["image_url_base"].rstrip("/") + "/" + key
        try:
            tmp = dst.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:  # noqa: S310 (official COCO host)
                shutil.copyfileobj(r, f)
            tmp.rename(dst)
            stats["images_downloaded"] += 1
            return dst
        except Exception as e:  # noqa: BLE001
            stats["image_errors"].append({"image_key": key, "error": repr(e)})
            return None

    def _load_isthing(self) -> None:
        """segments_json has no isthing flag; take it from the COCO panoptic category list (same category ids)."""
        import ijson

        self._isthing = {}
        pan = self.root / self.inputs["coco_panoptic"]
        if pan.is_file():
            with open(pan, "rb") as f:
                for c in ijson.items(f, "categories.item"):
                    self._isthing[int(c["id"])] = bool(int(c["isthing"]))

    def build(self, image_ids, image_dir: Path):
        """-> (iterator of scenes, stats filled while iterating)."""
        image_ids = [str(i) for i in image_ids]
        stats = {"images_cached": 0, "images_copied": 0, "images_downloaded": 0, "image_errors": [],
                 "scenes": 0, "rows_missing": [], "rows_total": 0, "masks_raw": 0, "objects": 0, "merged": 0,
                 "uncertain_pairs": 0, "masks_undecodable": 0}

        def gen():
            rows = self._rows(set(image_ids))
            self._load_isthing()
            for iid in image_ids:
                rs = rows.get(iid)
                if not rs:
                    stats["rows_missing"].append(iid)
                    continue
                rs.sort(key=lambda r: r["_row"])
                path = self._image(rs[0]["image_key"], image_dir, stats)
                if path is None:
                    continue
                yield self._scene(iid, rs, path, stats)
                stats["scenes"] += 1

        return gen(), stats

    def _label_for(self, rep: dict, cats: dict):
        sg = cats.get(rep["instance_id"])
        if not sg:
            return "unknown", None, {"label_source": "segments_json_missing"}
        label = sg.get("category_name") or "unknown"
        is_thing = None if "isthing" not in sg else bool(sg["isthing"])
        extra = {"label_source": "segments_json", "category_id": sg.get("category_id"), "iscrowd": sg.get("iscrowd")}
        if is_thing is None and extra.get("category_id") is not None:
            is_thing = self._isthing.get(int(extra["category_id"]))
        return label, is_thing, extra

    def _scene(self, iid: str, rs: list, path: Path, stats: dict) -> dict:
        members, phrases, cats = [], {}, {}
        for r in rs:
            groups = json.loads(r["groups_json"])
            masks = json.loads(r["masks_json"])
            for sg in json.loads(r.get("segments_json") or "[]"):
                cats[str(sg["id"])] = sg
            for g in groups:
                n_inst = len(g.get("instance_ids") or [])
                for inst in g.get("instance_ids") or []:
                    phrases.setdefault(f"r{r['_row']}:{inst}", ((g.get("text") or [None])[0], n_inst))
            for inst, m in masks.items():
                stats["masks_raw"] += 1
                rle = _rle(m)
                if rle is None:
                    stats["masks_undecodable"] += 1
                    continue
                raw = f"r{r['_row']}:{inst}"
                ph, gsize = phrases.get(raw, (None, None))
                members.append({"raw_id": raw, "row_index": r["_row"], "instance_id": str(inst), "rle": rle,
                                "phrase": ph, "phrase_group_size": gsize})
        objs_m, uncertain = merge_masks(members, float(self.inputs["iou_merge"]), float(self.inputs["iou_flag"]),
                                        float(self.inputs.get("iou_merge_same_name", IOU_MERGE_SAME_NAME)))
        stats["rows_total"] += len(rs)
        rep_oid = {}
        objects = []
        for o in objs_m:
            rep = o["representative"]
            oid = f"r{rep['row_index']}_{rep['instance_id']}"
            rep_oid[rep["raw_id"]] = oid
            label, is_thing, extra = self._label_for(rep, cats)
            objects.append({
                "object_id": oid, "label": label, "bbox_xywh": o["bbox_xywh"], "mask": rep["rle"],
                "mask_source": f"source:{self.config}.masks_json", "attributes": {},
                "source_object_id": rep["raw_id"], "is_thing": is_thing,
                "source_extra": {**extra, "instance_id": rep["instance_id"], "row_index": rep["row_index"],
                                 "area": o["area"], "members": o["members"], "overlap_uncertain": [],
                                 "names": o["names"], "name_conflict": o["name_conflict"]},
            })
        by_oid = {o["object_id"]: o for o in objects}
        for a, b, v in uncertain:
            by_oid[rep_oid[a]]["source_extra"]["overlap_uncertain"].append({"object_id": rep_oid[b], "iou": v})
            by_oid[rep_oid[b]]["source_extra"]["overlap_uncertain"].append({"object_id": rep_oid[a], "iou": v})
        dropped = [o for o in objects if not (o["bbox_xywh"][2] > 0 and o["bbox_xywh"][3] > 0)]   # empty masks
        objects = [o for o in objects if o["bbox_xywh"][2] > 0 and o["bbox_xywh"][3] > 0]
        kept_ids = {o["object_id"] for o in objects}
        for o in objects:
            o["source_extra"]["overlap_uncertain"] = [u for u in o["source_extra"]["overlap_uncertain"] if u["object_id"] in kept_ids]
        uncertain = [u for u in uncertain if rep_oid[u[0]] in kept_ids and rep_oid[u[1]] in kept_ids]
        stats["empty_masks_dropped"] = stats.get("empty_masks_dropped", 0) + len(dropped)
        id_map = {m["raw_id"]: o["object_id"] for o in objects for m in o["source_extra"]["members"]}
        empty_raw = [m["raw_id"] for o in dropped for m in o["source_extra"]["members"]]
        objects.sort(key=lambda o: (o["source_extra"]["row_index"], int(o["source_extra"]["instance_id"])
                                    if o["source_extra"]["instance_id"].isdigit() else o["source_extra"]["instance_id"]))
        n_merged = sum(len(o["source_extra"]["members"]) - 1 for o in objects)
        stats["objects"] += len(objects)
        stats["merged"] += n_merged
        stats["uncertain_pairs"] += len(uncertain)
        texts = []
        for r in rs:
            spans = []
            for gi, g in enumerate(json.loads(r["groups_json"])):
                for (s, e), txt in zip(g["char_spans"], g.get("text") or [None] * len(g["char_spans"])):
                    oids = [id_map.get(f"r{r['_row']}:{i}") for i in g.get("instance_ids") or []]
                    spans.append({"char_span": [int(s), int(e)], "text": txt if txt is not None else r["caption"][s:e],
                                  "object_ids": [x for x in oids if x], "group": gi,
                                  "raw_ids": [f"r{r['_row']}:{i}" for i in g.get("instance_ids") or []]})
            spans.sort(key=lambda x: x["char_span"][0])
            texts.append({"kind": "caption", "text": r["caption"], "answer": None, "spans": spans,
                          "source_id": f"row{r['_row']}", "source_image_id": r["image_id"]})
        r0 = rs[0]
        scene = {
            "scene_id": scene_id(self.dataset, self.config, self.split, iid),
            "source": {"dataset": self.dataset, "config": self.config, "split": self.split,
                       "version": self.source_version, "source_file": self.inputs["parquet"],
                       "extra_ids": {"parquet_rows": [r["_row"] for r in rs], "row_image_ids": [r["image_id"] for r in rs],
                                     "image_key": r0["image_key"], "image_source": "coco"}},
            "image": {"image_id": iid, "width": int(r0["width"]), "height": int(r0["height"]),
                      "local_path": str(path.relative_to(self.root)),
                      "extra": {"n_rows": len(rs), "n_masks_raw": len(members), "n_objects": len(objects),
                                "n_merged": n_merged, "n_uncertain_pairs": len(uncertain),
                                "dedup": {"rule": DEDUP_RULE, "iou_merge": float(self.inputs["iou_merge"]),
                                          "iou_flag": float(self.inputs["iou_flag"]),
                                          "iou_merge_same_name": float(self.inputs.get("iou_merge_same_name", IOU_MERGE_SAME_NAME))},
                                "n_name_conflicts": sum(o["name_conflict"] for o in objs_m),
                                "object_id_map": id_map, "empty_masks_dropped": empty_raw}},
            "objects": objects,
            "relations": [],
            "texts": texts,
        }
        scene["fields_present"] = fields_present(scene)
        return scene
