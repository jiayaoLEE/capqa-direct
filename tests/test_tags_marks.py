"""Tagged caption, object list and the marked images (layout reference)."""
import numpy as np

from capqa import marks, tags
from conftest import rle


def test_tagged_caption_numbers_by_first_mention_and_keeps_pronouns(scene):
    t = tags.build(scene)
    assert t["tagged_caption"] == ("<A boy:1> is walking on <the road:2>. There is <a big green tree:3> besides <him:1>. "
                                   "<He:1> is very happy. <Two dogs:4,5> follow.")
    assert [o["object_id"] for o in t["objects"]] == ["boy", "road", "tree", "dog1", "dog2"]
    assert t["objects"][0]["phrases"] == ["A boy"] and t["objects"][0]["mentions"] == 3      # pronouns are not names
    assert t["objects"][3]["group_phrases"] == ["Two dogs"] and not t["objects"][3]["phrases"]
    assert t["stats"]["n_untagged_objects"] == 1 and t["stats"]["unlinked_pronouns"] == []
    assert set(t["masks"]) == {1, 2, 3, 4, 5}


def test_unlinked_pronoun_is_counted_not_tagged(scene):
    scene["texts"][0]["spans"] = [s for s in scene["texts"][0]["spans"] if s["text"] != "him"]
    t = tags.build(scene)
    assert "besides him." in t["tagged_caption"] and t["stats"]["unlinked_pronouns"] == ["him"]


def test_nested_spans(scene):
    text = "a man holding an umbrella stands"
    scene["texts"][0] = {"kind": "caption", "text": text, "spans": [
        {"char_span": [0, 25], "text": "a man holding an umbrella", "object_ids": ["boy"]},
        {"char_span": [14, 25], "text": "an umbrella", "object_ids": ["tree"]}]}
    assert tags.build(scene)["tagged_caption"] == "<a man holding <an umbrella:2>:1> stands"


def test_all_masks_numbers_every_mask_after_the_caption(scene):
    t = tags.build(scene, all_masks=True)
    assert [o["object_id"] for o in t["objects"]] == ["boy", "road", "tree", "dog1", "dog2", "unnamed"]
    assert t["objects"][5]["id"] == 6 and t["objects"][5]["in_caption"] is False and 6 in t["masks"]
    assert t["stats"]["n_tagged_objects"] == 5 and t["stats"]["n_listed_objects"] == 6
    assert tags.build(scene)["tagged_caption"] == t["tagged_caption"]          # the caption's numbers do not change
    assert tags.object_list_text(t["objects"]).splitlines()[-1] == "6: unnamed   [not in the caption; dataset label]"
    assert tags.readable_label("wall-other-merged") == "wall" and tags.readable_label("floor-wood") == "floor wood"


def test_decode_mask():
    m = tags.decode_mask(rle(2, 3, 5, 7))
    assert m.dtype == bool and m.shape == (60, 80) and m.sum() == 12 and m[3, 2] and not m[7, 5]


def test_overlapping_masks_go_to_different_marked_images(scene, tmp_path):
    scene["objects"][2]["mask"] = rle(32, 22, 60, 48)          # the tree now overlaps the boy
    t = tags.build(scene)
    drawn = marks.ensure(tmp_path / "m", tmp_path / "data" / "img.jpg", t["masks"], "sig")
    layer_of = {i: k for k, lay in enumerate(drawn["layers"]) for i in lay}
    assert layer_of[1] != layer_of[3] and sorted(layer_of) == [1, 2, 3, 4, 5]
    assert len(drawn["layers"]) == 2 and drawn["files"][0]["path"].endswith(".jpg")   # 5 masks: one panel, split by the overlap
    blocks = marks.blocks(tmp_path / "data" / "img.jpg", drawn)
    assert sum(b["type"] == "image" for b in blocks) == 1 + len(drawn["layers"])
    assert [b["role"] for b in blocks if b["type"] == "image"] == ["A", "M1", "M2"]
    assert all(b["sha256"] for b in blocks if b["type"] == "image")


def test_marked_images_follow_the_reference_panels():
    """Objects before background regions, larger first, 10 per image, colour by that order."""
    masks = {i + 1: np.zeros((40, 400), bool) for i in range(25)}
    for i, m in masks.items():
        m[5:5 + i, (i - 1) * 16:(i - 1) * 16 + 12] = True           # mask i has height i: 25 is the largest
    is_thing = {i: i != 25 for i in masks}                         # the largest one is a background region
    lay, colours = marks.layers(masks, is_thing)
    order = list(range(24, 0, -1)) + [25]
    assert lay == [order[0:10], order[10:20], order[20:25]]
    assert [colours[i] for i in order[:3]] == list(marks.PALETTE[:3]) and colours[order[20]] == marks.PALETTE[0]


def test_overlaps_threshold():
    a = np.zeros((10, 100), bool)
    b = np.zeros((10, 100), bool)
    a[:, :50] = True
    b[:, 49:] = True                 # 10 shared pixels of the 500 of the smaller mask: 2%
    assert marks.overlaps(a, b)
    b[:, 49] = False
    b[0, 49] = True                  # 1 shared pixel: below 2%
    assert not marks.overlaps(a, b)
