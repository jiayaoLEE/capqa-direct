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


def _valid_scene():
    s = {"scene_id": "d:c:s:1", "source": {"dataset": "d", "config": "c", "split": "s", "version": "v"},
         "image": {"image_id": "1", "width": 4, "height": 4, "local_path": "a.jpg"},
         "objects": [{"object_id": "o1", "label": "cup", "bbox_xywh": [0, 0, 1, 1], "mask": {"size": [4, 4], "counts": "x"}},
                     {"object_id": "o2", "label": "table", "bbox_xywh": [0, 1, 4, 3], "mask": None}],
         "relations": [{"subject_id": "o1", "predicate": "on", "object_id": "o2"}],
         "texts": [{"kind": "caption", "text": "a cup", "spans": [{"char_span": [0, 5], "object_ids": ["o1"]}]}]}
    from capqa.scenes import fields_present
    s["fields_present"] = fields_present(s)
    return s


@pytest.mark.parametrize("change, error", [
    (lambda s: s.pop("texts"), "missing texts"),
    (lambda s: s["source"].update(version=""), "source.version empty"),
    (lambda s: s["image"].update(width=None), "image.width empty"),
    (lambda s: s["image"].update(image_id="2"), "scene_id does not match source + image_id"),
    (lambda s: s["image"].update(extra=["x"]), "image.extra must be a mapping"),
    (lambda s: s["objects"][1].update(object_id="o1"), "object_id missing or duplicate: 'o1'"),
    (lambda s: s["objects"][0].update(object_id=""), "object_id missing or duplicate: ''"),
    (lambda s: s["objects"][0].update(bbox_xywh=[0, 0, 1]), "o1: bad bbox_xywh [0, 0, 1]"),
    (lambda s: s["objects"][0].update(mask={"counts": "x"}), "o1: mask must be COCO RLE {size, counts} or null"),
    (lambda s: s["relations"][0].update(object_id="o9"), "relation refers to unknown object"),
    (lambda s: s["texts"][0].update(kind="question"), "bad text kind 'question'"),
    (lambda s: s["texts"][0]["spans"][0].update(object_ids=["o7"]), "text span refers to unknown object o7"),
    (lambda s: s.update(fields_present=["objects"]), "fields_present does not match content"),
])
def test_validate_scene_each_error(change, error):
    s = _valid_scene()
    assert validate_scene(s) == []
    change(s)
    errs = validate_scene(s)
    assert any(e.startswith(error) for e in errs), errs


def test_build_refuses_missing_source(tmp_path):
    root = _project(tmp_path)
    (root / "data/raw/panoptic_train2017.json").unlink()
    with pytest.raises(SystemExit, match="input coco_panoptic missing: .*panoptic_train2017.json"):
        build(root, "b")
    assert not (root / "data/scenes/b").exists()


def test_build_refuses_changed_panoptic_categories(tmp_path):
    root = _project(tmp_path)
    (root / "data/raw/panoptic_train2017.json").write_text(json.dumps({"categories": [], "annotations": []}))
    with pytest.raises(SystemExit, match="coco_panoptic checksum differs from the frozen bench set b"):
        build(root, "b")


def test_build_lists_invalid_and_missing_scenes(tmp_path):
    """An image whose size differs from the annotation is listed as invalid and not written; an image id without a
    parquet row is counted as missing; the other scenes are written."""
    root = _project(tmp_path)
    Image.new("RGB", (W + 1, H), (0, 0, 0)).save(root / "data/local_images/train2017/000000000001.jpg")
    bench = yaml.safe_load((root / "configs/bench/b.yaml").read_text())
    bench["dev_image_ids"] = ["000000000002", "000000000001", "000000000099"]
    (root / "configs/bench/b.yaml").write_text(yaml.safe_dump(bench))
    man = build(root, "b")
    d = man["sets"]["dev"]
    assert d["requested"] == 3 and d["scenes"] == 1 and d["builder_stats"]["rows_missing"] == ["000000000099"]
    assert d["invalid"] == [{"scene_id": "concor_coconut_pancap:coconut_pancap:train:000000000001",
                             "errors": [f"image size {(W + 1, H)} != annotation {(W, H)}"]}]
    assert [s["image"]["image_id"] for s in load_scenes(root / "data/scenes/b/dev/scenes.jsonl")] == ["000000000002"]
    assert list(d["image_sha256"]) == ["000000000002"]
