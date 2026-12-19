"""Scene records from a tiny synthetic coconut_pancap-shaped parquet (no network: images come from a local folder)."""
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from PIL import Image
from pycocotools import mask as mu

from capqa import tags
from capqa.scenes import load_scenes, validate_scene
from capqa.scenes.bench import build, sample_order
from capqa.scenes.pancap import merge_masks
from capqa.util import sha256_file

W, H = 80, 60
CATS = [{"id": 1, "name": "cup", "isthing": 1}, {"id": 2, "name": "dining table", "isthing": 1},
        {"id": 3, "name": "wall-other-merged", "isthing": 0}]


def _rle(x, y, w, h):
    m = np.zeros((H, W), np.uint8)
    m[y:y + h, x:x + w] = 1
    return {"size": [H, W], "counts": mu.encode(np.asfortranarray(m))["counts"].decode()}


def _project(root, n=4):
    rows = []
    img_dir = root / "data/local_images/train2017"
    img_dir.mkdir(parents=True)
    for i in range(n):
        iid = f"{i + 1:012d}"
        Image.new("RGB", (W, H), (40 * i, 90, 160)).save(img_dir / f"{iid}.jpg")
        cap = "a cup on the dining table near the wall"
        groups = [{"char_spans": [[0, 5]], "text": ["a cup"], "instance_ids": ["1"]},
                  {"char_spans": [[9, 25]], "text": ["the dining table"], "instance_ids": ["2"]},
                  {"char_spans": [[31, 39]], "text": ["the wall"], "instance_ids": ["3"]}]
        masks = {"1": _rle(10, 30, 10, 10), "2": _rle(5, 40, 60, 15), "3": _rle(0, 0, 80, 25)}
        segs = [{"id": 1, "category_id": 1, "category_name": "cup", "iscrowd": 0},
                {"id": 2, "category_id": 2, "category_name": "dining table", "iscrowd": 0},
                {"id": 3, "category_id": 3, "category_name": "wall-other-merged", "iscrowd": 0}]
        rows.append({"image_key": f"train2017/{iid}.jpg", "image_id": iid, "height": H, "width": W, "caption": cap,
                     "groups_json": json.dumps(groups), "masks_json": json.dumps(masks), "segments_json": json.dumps(segs)})
    raw = root / "data/raw"
    raw.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), raw / "coconut_pancap.parquet")
    (raw / "panoptic_train2017.json").write_text(json.dumps({"categories": CATS, "annotations": []}))
    bench = {"bench_set_id": "b", "dataset": "concor_coconut_pancap",
             "inputs": {"parquet": "data/raw/coconut_pancap.parquet", "coco_panoptic": "data/raw/panoptic_train2017.json",
                        "parquet_sha256": sha256_file(raw / "coconut_pancap.parquet"),
                        "coco_panoptic_sha256": sha256_file(raw / "panoptic_train2017.json"),
                        "local_image_sources": ["data/local_images"]},
             "dev_image_ids": ["000000000002", "000000000001"], "heldout_image_ids": []}
    (root / "configs/bench").mkdir(parents=True)
    (root / "configs/bench/b.yaml").write_text(yaml.safe_dump(bench))
    return root


def test_build_scenes_valid(tmp_path):
    root = _project(tmp_path)
    man = build(root, "b")
    assert man["sets"]["dev"]["scenes"] == 2 and man["sets"]["dev"]["invalid"] == []
    assert man["sets"]["dev"]["builder_stats"]["images_copied"] == 2
    scenes = list(load_scenes(root / "data/scenes/b/dev/scenes.jsonl"))
    assert [s["image"]["image_id"] for s in scenes] == ["000000000002", "000000000001"]      # the bench order
    s = scenes[0]
    assert validate_scene(s) == [] and s["scene_id"] == "concor_coconut_pancap:coconut_pancap:train:000000000002"
    assert s["image"]["local_path"] == "data/cache/concor_coconut_pancap/images/000000000002.jpg"
    assert [(o["object_id"], o["label"], o["is_thing"]) for o in s["objects"]] == [
        ("r1_1", "cup", True), ("r1_2", "dining table", True), ("r1_3", "wall-other-merged", False)]
    cap = s["texts"][0]
    assert all(cap["text"][a:b] == sp["text"] for sp in cap["spans"] for a, b in [sp["char_span"]])
    t = tags.build(s)
    assert t["tagged_caption"] == "<a cup:1> on <the dining table:2> near <the wall:3>"
    assert build(root, "b")["sets"]["dev"]["builder_stats"]["images_cached"] == 2               # not fetched again


def test_build_refuses_changed_source(tmp_path):
    root = _project(tmp_path)
    p = root / "data/raw/coconut_pancap.parquet"
    p.write_bytes(p.read_bytes() + b"x")
    with pytest.raises(SystemExit, match="checksum"):
        build(root, "b")


def test_merge_is_greedy_not_transitive():
    a, b = _rle(0, 0, 20, 20), _rle(0, 0, 20, 19)        # IoU 0.95: merged
    c = _rle(30, 30, 10, 10)
    objs, unc = merge_masks([{"raw_id": "r0:1", "rle": a}, {"raw_id": "r0:2", "rle": b}, {"raw_id": "r0:3", "rle": c}])
    assert len(objs) == 2 and [m["raw_id"] for m in objs[0]["members"]] == ["r0:1", "r0:2"] and unc == []


def test_sample_order_is_seeded_and_stable():
    ids = [f"{i:012d}" for i in range(50)]
    assert sample_order(1, ids) == sample_order(1, list(reversed(ids))) != sample_order(2, ids)


def test_validate_scene_catches_errors():
    s = {"scene_id": "x", "source": {"dataset": "d", "config": "c", "split": "s", "version": "v"},
         "image": {"image_id": "1", "width": 1, "height": 1, "local_path": "a"},
         "objects": [{"object_id": "o", "label": "", "bbox_xywh": [0, 0, 0, 1]}], "relations": [], "texts": [],
         "fields_present": []}
    e = validate_scene(s)
    assert any("scene_id" in x for x in e) and any("bbox" in x for x in e) and any("label" in x for x in e)
