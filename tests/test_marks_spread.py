"""Marked images, layout ``spread``: small objects outlined with an outside badge and leader, no badge on a badge or on
a small mask, overlapping masks apart, crowded neighbours spread; the default layout ``reference`` renders the pinned
arrays."""
import hashlib

import numpy as np
import pytest

from capqa import marks


def _box(shape, x0, y0, x1, y1):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return m


def _hit(r, s):
    return r[0] < s[2] and s[0] < r[2] and r[1] < s[3] and s[1] < r[3]


def _crowd(shape=(300, 400)):
    """12 tiny masks packed in a cluster (6 px apart), 6 tiny ones far apart, one background region."""
    masks, k = {}, 1
    for r in range(2):
        for c in range(6):
            masks[k] = _box(shape, 40 + c * 14, 40 + r * 14, 40 + c * 14 + 8, 40 + r * 14 + 8)
            k += 1
    for c in range(6):
        masks[k] = _box(shape, 30 + c * 60, 250, 36 + c * 60, 256)
        k += 1
    masks[k] = _box(shape, 0, 200, 400, 240)
    return masks, {i: i != k for i in masks}


def _leader_hits(masks, ids, bd, i):
    """Whether i's leader (with casing) touches another small mask, another badge or another leader."""
    shape = next(iter(masks.values())).shape
    ys, xs = marks.line_pixels(bd[i]["leader"], shape)
    small = any(marks.is_small(masks[j], j) and masks[j][ys, xs].any() for j in ids if j != i)
    badges = any(((xs >= r[0]) & (xs < r[2]) & (ys >= r[1]) & (ys < r[3])).any()
                 for j, r in ((j, bd[j]["rect"]) for j in bd if j != i))
    lm = np.zeros(shape, bool)
    for j in bd:
        if j != i and bd[j]["leader"]:
            lm[marks.line_pixels(bd[j]["leader"], shape)] = True
    return small or badges or bool(lm[ys, xs].any())


def test_small_mask_outlined_not_filled_badge_outside_large_mask_filled():
    """A small object's pixels stay as in the image, an outline in its colour lies around it, its badge is outside with
    a leader (colour over a black casing); a large mask is filled."""
    shape = (200, 300)
    masks = {1: _box(shape, 0, 140, 300, 200), 2: _box(shape, 150, 60, 156, 64)}       # 2: a 6x4 object
    assert marks.is_small(masks[2], 2) and not marks.is_small(masks[1], 1)
    lay, col, badges = marks.spread_layout(masks, {1: False, 2: True})
    assert len(lay) == 1
    bd = badges[0]
    assert bd[2]["small"] and not bd[2]["inside"] and bd[2]["leader"] and not _leader_hits(masks, lay[0], bd, 2)
    r = bd[2]["rect"]
    ring = marks.cv2.dilate(masks[2].astype(np.uint8), marks._disk(marks.RING_OUT)).astype(bool)
    assert not ring[r[1]:r[3], r[0]:r[2]].any()               # the badge keeps clear of the outline too
    assert bd[1]["inside"] and bd[1]["rect"] == list(marks.reference_rect(marks._label_point(masks[1].astype(np.uint8)), "1", shape))
    rng = np.random.default_rng(3)
    img = rng.integers(0, 255, shape + (3,), dtype=np.uint8)
    out = marks.render_spread(img, masks, lay[0], col, bd)
    assert (out[masks[2]] == img[masks[2]]).all()             # not filled: no pixel of the object changes
    centre = (marks.cv2.dilate(masks[2].astype(np.uint8), marks._disk(marks.OUTLINE_D)).astype(bool)
              & ~marks.cv2.erode(marks.cv2.dilate(masks[2].astype(np.uint8), marks._disk(marks.OUTLINE_D)),
                                 np.ones((3, 3), np.uint8)).astype(bool))
    assert (out[centre] == col[2]).all(axis=1).mean() > 0.8   # the outline, in the object's colour
    big = masks[1].copy()
    big[r[1]:r[3], r[0]:r[2]] = False
    assert (out[big] != img[big]).any(axis=1).mean() > 0.95   # the large mask is filled
    ys, xs = marks.line_pixels(bd[2]["leader"], shape)
    assert (out[ys, xs] == 0).all(axis=1).any()                # the leader's black casing


def test_small_object_pixels_kept_when_a_large_mask_touches_it():
    """A large mask overlapping a small one by less than the overlap test: its fill and contour leave the small
    object's pixels alone, the small object's outline is drawn on top."""
    shape = (200, 300)
    big = _box(shape, 20, 20, 280, 180)
    big[90:96, 100:110] = False
    small = _box(shape, 100, 90, 110, 96)                      # 10x6 in the hole, touching the large mask's edge
    masks = {1: big, 2: small}
    assert marks.is_small(small, 2) and not marks.overlaps(big, small)
    lay, col, badges = marks.spread_layout(masks, {})
    assert lay == [[1, 2]]                                     # shares the image of the mask around it
    img = np.random.default_rng(5).integers(0, 255, shape + (3,), dtype=np.uint8)
    out = marks.render_spread(img, masks, lay[0], col, badges[0])
    assert (out[small] == img[small]).all()
    ring = marks.cv2.dilate(small.astype(np.uint8), marks._disk(marks.OUTLINE_D)).astype(bool)
    ring &= ~marks.cv2.erode(ring.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    assert (out[ring] == col[2]).all(axis=1).mean() > 0.8      # the outline on top of the large fill


def test_small_object_shares_the_image_of_the_fill_around_it():
    """A small object inside a large mask shares its image; its badge and leader may lie on the large mask but not on
    another small mask or badge."""
    shape = (200, 300)
    big = _box(shape, 20, 20, 280, 180)
    big[90:96, 100:108] = False                                # holes: the small objects sit in them, no overlap
    big[88:94, 120:126] = False
    masks = {1: big, 2: _box(shape, 100, 90, 108, 96), 3: _box(shape, 120, 88, 126, 94)}
    o = marks.objects(masks)
    assert marks.surrounds(o[2], o[1]) and not marks.overlaps(masks[1], masks[2])
    lay, _, badges = marks.spread_layout(masks, {})
    assert lay == [[1, 2, 3]]                                  # one image: no conflict any more
    bd = badges[0]
    for i in (2, 3):
        r = bd[i]["rect"]
        assert not bd[i]["inside"] and masks[1][r[1]:r[3], r[0]:r[2]].any()    # on the large mask: allowed
        assert not any(masks[j][r[1]:r[3], r[0]:r[2]].any() for j in (2, 3))
        assert not bd[i]["leader"] or not _leader_hits(masks, lay[0], bd, i)
    assert not _hit(bd[2]["rect"], bd[3]["rect"])


def test_no_badge_on_badge_or_small_mask_and_no_leader_over_a_mask():
    masks, is_thing = _crowd()
    lay, _, badges = marks.spread_layout(masks, is_thing)
    small = {i: marks.is_small(m, i) for i, m in masks.items()}
    assert sum(small.values()) == 18
    for ids, bd in zip(lay, badges):
        assert set(bd) == set(ids)
        rects = list(bd.values())
        assert not any(_hit(rects[a]["rect"], rects[b]["rect"]) for a in range(len(rects)) for b in range(a + 1, len(rects)))
        for i, x in bd.items():
            r = x["rect"]
            assert not any(small[j] and masks[j][r[1]:r[3], r[0]:r[2]].any() for j in ids if j != i)
            if small[i]:
                assert not masks[i][r[1]:r[3], r[0]:r[2]].any()
            if x["leader"]:
                assert not _leader_hits(masks, ids, bd, i)


def test_overlapping_masks_in_different_images():
    shape = (200, 300)
    masks = {1: _box(shape, 20, 20, 120, 120), 2: _box(shape, 60, 60, 160, 160), 3: _box(shape, 200, 20, 280, 100)}
    lay, _, _ = marks.spread_layout(masks, {})
    where = {i: k for k, ids in enumerate(lay) for i in ids}
    assert where[1] != where[2] and sorted(where) == [1, 2, 3]


def test_crowded_neighbours_split_and_no_fixed_count():
    masks, is_thing = _crowd()
    lay, _, _ = marks.spread_layout(masks, is_thing)
    where = {i: k for k, ids in enumerate(lay) for i in ids}
    for a in range(1, 13):                                     # cluster neighbours closer than SMALL_GAP: apart
        if a % 6:
            assert where[a] != where[a + 1]
        if a <= 6:
            assert where[a] != where[a + 6]
    per = [sum(1 <= i <= 12 for i in ids) for ids in lay]
    assert max(per) - min(per) <= 2                             # the cluster is shared out, not packed into image 1
    assert marks.spread_layout(masks, is_thing) == marks.spread_layout(masks, is_thing)    # deterministic
    shape = (300, 600)                                         # 15 large objects far apart: one image (reference: 2)
    sparse = {i: _box(shape, (i % 5) * 120 + 10, (i // 5) * 100 + 10, (i % 5) * 120 + 90, (i // 5) * 100 + 80)
              for i in range(15)}
    assert len(marks.spread_layout(sparse, {})[0]) == 1 and len(marks.layers(sparse, {})[0]) == 2


def _scene():
    rng = np.random.default_rng(7)
    img = rng.integers(0, 255, (300, 900, 3), dtype=np.uint8)
    masks = {}
    for i in range(1, 16):
        x, y, s = (i * 53) % 820, (i * 37) % 240, 4 + (i * 7) % 40
        masks[i] = _box((300, 900), x, y, x + s + 5, y + s)
    masks[16] = _box((300, 900), 0, 200, 900, 300)
    return img, masks, {i: i != 16 for i in masks}


def test_reference_layout_unchanged():
    """The reference layout renders exactly these arrays (pinned hashes)."""
    img, masks, is_thing = _scene()
    lay, col = marks.layers(masks, is_thing)
    assert lay == [[11, 5, 10, 4, 15, 9, 3, 14, 8, 2], [13, 7, 1, 12, 6], [16]]
    got = [hashlib.sha256(np.ascontiguousarray(marks.render(img, masks, ids, col)).tobytes()).hexdigest() for ids in lay]
    assert got == ["44c6299e4424526977c10537b6950314d12a8ed5fba7cad4c13dcfdd83e8ad0b",
                   "2dd1c69343738e51567c49d3f738e7eaf190b1e13619e727085ed258c9bf7d9e",
                   "85540937bfb06bba18670487d8b33ab77791721cb9913989dbcfd74ee2143ddd"]
    assert marks.MARKS_VERSION == "capqa_marks.v3"


def test_spread_layout_unchanged():
    """The spread layout (the one the run config uses) renders exactly these arrays (pinned hashes): the marked
    images are part of every request, so a change here changes the model-cache keys."""
    img, masks, is_thing = _scene()
    lay, col, badges = marks.spread_layout(masks, is_thing)
    assert lay == [[11, 5, 14, 8, 2], [10, 4, 7, 12, 6], [15, 9, 3, 13, 1, 16]]
    got = [hashlib.sha256(np.ascontiguousarray(marks.render_spread(img, masks, ids, col, badges[k])).tobytes()).hexdigest()
           for k, ids in enumerate(lay)]
    assert got == ["17476b3585e0a01848d7f6f474f8cf098885668623c5b5c7453e24bdf8f1cba6",
                   "1c14b183d4a8f6cd563ac18b06ab2d0dc6b16c79e696e1f98b32f6f23cbe0358",
                   "a718186074de291f59c1870bffc9396d7c0b7d0e16f36076f77bf2cb85b97baa"]


def test_ensure_spread_own_version_and_cache(tmp_path):
    img, masks, is_thing = _scene()
    p = tmp_path / "img.png"
    marks.cv2.imwrite(str(p), img)
    ref = marks.ensure(tmp_path / "a", p, masks, "sig", is_thing)
    spr = marks.ensure(tmp_path / "b", p, masks, "sig", is_thing, "spread")
    assert ref["marks_version"] == marks.MARKS_VERSION and "badges" not in ref["files"][0]
    assert spr["marks_version"] == marks.SPREAD_VERSION and spr["layout"] == "spread" and "badges" in spr["files"][0]
    assert marks.ensure(tmp_path / "b", p, masks, "sig", is_thing, "spread") == spr
    with pytest.raises(ValueError):
        marks.ensure(tmp_path / "c", p, masks, "sig", is_thing, "nope")


def test_pipeline_setting_threads_through(tmp_path):
    import cv2

    from capqa.calls import Role
    from capqa.pipeline import ScenePipeline
    from conftest import CAPTION, rle, span

    img = tmp_path / "data" / "img.jpg"
    img.parent.mkdir(parents=True)
    cv2.imwrite(str(img), np.full((60, 80, 3), 127, np.uint8))
    sc = {"scene_id": "t:1", "image": {"image_id": "1", "local_path": "data/img.jpg", "width": 80, "height": 60},
          "objects": [{"object_id": "boy", "label": "boy", "mask": rle(30, 20, 40, 45)},
                      {"object_id": "road", "label": "road", "mask": rle(0, 45, 80, 60)}],
          "texts": [{"kind": "caption", "text": CAPTION, "spans": [span("A boy", ["boy"]), span("the road", ["road"])]}]}
    role = Role("r", {"provider": "scripted", "model": "m"})
    base = {"direct": True, "question_tags": True, "direct_system_prompt": "capqa_direct_system.v19",
            "direct_user_prompt": "capqa_direct_user.v1"}
    ref = ScenePipeline(base, role).inputs(tmp_path, "ds", sc)
    spr = ScenePipeline({**base, "marks_layout": "spread"}, role).inputs(tmp_path, "ds", sc)
    assert ref["marks"]["marks_version"] == marks.MARKS_VERSION and spr["marks"]["marks_version"] == marks.SPREAD_VERSION
    assert "__spread" in spr["marks"]["files"][0]["path"] and "__spread" not in ref["marks"]["files"][0]["path"]
    assert spr["marks"]["signature"].endswith(";layout:spread") and ";layout" not in ref["marks"]["signature"]
    with pytest.raises(ValueError):
        ScenePipeline({**base, "marks_layout": "x"}, role)
