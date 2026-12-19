"""The model's images: the original image and the marked images (Set-of-Mark), each object filled in a colour and
numbered with the number the tagged caption gives it.

Layout ``reference`` (the default):

- presentation order: objects before background regions, then larger first (sqrt of the relative area);
- colour and panel from that order: ``PALETTE[order % 20]``, ``panel = order // 10`` (at most 10 masks per panel);
- the overlay: image at most 768 px on its long side, each mask filled with its colour, a 2 px contour, fill blended
  at alpha 0.35, then a number badge (font scale 0.62) at the deepest interior point (``_label_point``), badges last;
  written as JPEG quality 88;
- masks that overlap are never in one image: a panel whose masks overlap is split, each mask going to the first image
  of that panel where it overlaps nothing.

Layout ``spread`` (config ``marks_layout: spread``) keeps the colours, the numbers, the fill and contour of every mask,
the image size and the JPEG quality, and changes (``spread_layout``, ``render_spread``):

1. small objects: an object is *small* when its badge, placed as layout ``reference`` places it (centred on the deepest
   interior point), would cover more than ``SMALL_SHARE`` (20%) of its mask. A small object is not filled: its outline
   is the contour of the mask grown by ``OUTLINE_D`` (3) px, ``OUTLINE_PX`` (2) px in its colour over a 1 px dark
   casing, drawn on top of any larger mask, and its own pixels are left exactly as in the image. Its badge goes
   outside it, clear of the outline, joined to the outline by a leader in its colour over a black casing. Larger
   objects are filled (alpha 0.35, 2 px contour), their fill never painted on a small object's pixels; their badge
   stays on the deepest point, moved to another interior point (or outside) only when that place breaks a rule.
2. a badge never covers another badge (``BADGE_GAP`` px apart), a small mask with its outline (``CLEAR_PX``) or another
   leader of the same image; a leader, casing included, crosses no small mask, badge or other leader. Both may lie on
   a mask that is not small (an object or background region); among the allowed places the one covering the least of
   the other masks is taken (object pixels 1, background-region pixels 0.25), plus 3 per px of leader length.
3. two masks never share a marked image when they overlap (the same test as ``reference``), when both are small and
   their boxes are closer than ``SMALL_GAP`` (8) px (crowding), or when rule 2 leaves no badge or leader place. A mask
   whose fill surrounds a small object may share its image.
4. the number of marked images is not fixed: it starts at a lower bound (a clique of the must-stay-apart graph found
   greedily) and grows by one until a greedy assignment places every mask. Masks go most constrained first (most
   must-stay-apart masks, then most neighbours within ``NEAR_PX``), each to the image holding the fewest of its
   neighbours, then the fewest masks. Deterministic: only sorting by fixed keys, no randomness.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from .util import sha256_file

MARKS_VERSION = "capqa_marks.v3"
MAX_SIDE, PER_PANEL, ALPHA, JPEG_QUALITY, CONTOUR_PX, BADGE_SCALE = 768, 10, 0.35, 88, 2, 0.62
OVERLAP_MIN = 0.02      # two masks overlap when the shared area is at least this share of the smaller one
PALETTE = ((54, 67, 244), (34, 189, 255), (60, 200, 60), (240, 120, 40), (180, 60, 220), (0, 215, 255), (200, 90, 130),
           (80, 175, 76), (255, 100, 180), (0, 140, 255), (139, 195, 74), (255, 87, 34), (156, 39, 176), (0, 188, 212),
           (121, 85, 72), (233, 30, 99), (63, 81, 181), (205, 220, 57), (255, 152, 0), (96, 125, 139))   # BGR
LAYOUTS = ("reference", "spread")
SPREAD_VERSION = "capqa_marks_spread.v5"
SMALL_SHARE = 0.20      # rule 1: a badge on the deepest point covering more than this share of its mask -> small object
RING_W, RING_SHARE = 4, 0.30    # the ring around a small object, for ``surrounds`` (measured only, no rule uses it)
SMALL_GAP = 8           # crowding: two small objects whose boxes are closer than this are in different images
BADGE_GAP = 3           # px between two badges (and between a badge and another leader)
LEADER_PX = 2           # leader line width; a black casing 1 px wider on each side is drawn under it
NEAR_PX = 48            # masks whose boxes are closer than this are neighbours, spread over the images
STUFF_WEIGHT = 0.25     # covering a background region costs this much per pixel, an object 1
GAPS = (1, 4, 8, 14, 22, 34, 50, 70, 100)       # outside badge: distances from the object's outline box
N_ANGLES = 16


def overlaps(a: np.ndarray, b: np.ndarray) -> bool:
    small = min(int(a.sum()), int(b.sum()))
    return small > 0 and int((a & b).sum()) / small >= OVERLAP_MIN


def _label_point(mask: np.ndarray):
    """The deepest interior point of a mask (maximum of its distance transform)."""
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return int(x), int(y)


def _badge(img: np.ndarray, xy, text: str, color, scale: float) -> None:
    """A number badge centred on ``xy`` (kept inside the image): black frame, colour fill, black or white text."""
    font = cv2.FONT_HERSHEY_DUPLEX
    th_ = max(1, int(round(scale * 1.6)))
    (tw, th), base = cv2.getTextSize(text, font, scale, th_)
    pad = max(3, int(4 * scale))
    x = int(np.clip(xy[0] - tw // 2 - pad, 0, img.shape[1] - tw - 2 * pad - 1))
    y = int(np.clip(xy[1] - th // 2 - pad, 0, img.shape[0] - th - base - 2 * pad - 1))
    w, h = tw + 2 * pad, th + base + 2 * pad
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 0), -1)
    cv2.rectangle(img, (x + 1, y + 1), (x + w - 1, y + h - 1), color, -1)
    lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    fg = (0, 0, 0) if lum > 150 else (255, 255, 255)
    cv2.putText(img, text, (x + pad, y + pad + th), font, scale, fg, th_, cv2.LINE_AA)


def presentation_order(masks: dict, is_thing: dict) -> list:
    """ids in presentation order: objects first, then by descending sqrt(relative area)."""
    def rel(i):
        m = masks[i]
        return round(float(m.sum()) / float(m.shape[0] * m.shape[1]), 5)
    return sorted((i for i in masks if masks[i].any()), key=lambda i: (-int(bool(is_thing.get(i, True))), -(rel(i) ** 0.5)))


def layers(masks: dict, is_thing: dict) -> tuple:
    """-> ([[ids of marked image 1], ...], {id: colour}). Panels of ``PER_PANEL`` in presentation order; inside a panel,
    masks that overlap are put in different images."""
    order = presentation_order(masks, is_thing)
    colours = {i: PALETTE[k % len(PALETTE)] for k, i in enumerate(order)}
    out = []
    for p0 in range(0, len(order), PER_PANEL):
        images: list = []
        for i in order[p0:p0 + PER_PANEL]:
            for img in images:
                if not any(overlaps(masks[i], masks[j]) for j in img):
                    img.append(i)
                    break
            else:
                images.append([i])
        out += images
    return out, colours


def render(img: np.ndarray, masks: dict, ids: list, colours: dict) -> np.ndarray:
    side = max(img.shape[:2])
    if side > MAX_SIDE:
        f = MAX_SIDE / side
        img = cv2.resize(img, (int(round(img.shape[1] * f)), int(round(img.shape[0] * f))), interpolation=cv2.INTER_AREA)
    out, fill, small = img.copy(), img.copy(), {}
    for i in ids:
        m = masks[i].astype(np.uint8)
        if m.shape[:2] != img.shape[:2]:
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        if not m.any():
            continue
        small[i] = m
        fill[m.astype(bool)] = colours[i]
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, colours[i], CONTOUR_PX, cv2.LINE_AA)
    out = cv2.addWeighted(fill, ALPHA, out, 1 - ALPHA, 0)
    for i, m in small.items():                      # badges last so no fill lands on them
        _badge(out, _label_point(m), str(i), colours[i], BADGE_SCALE)
    return out


# ------------------------------------------------------------------------------------------------ layout "spread"
# A small object is not filled; its outline is the contour of the mask grown by OUTLINE_D, OUTLINE_PX wide in its
# colour over a dark casing 1 px wider on each side, so it lies outside the object's pixels.
OUTLINE_D, OUTLINE_PX = 3, 2
RING_OUT = OUTLINE_D + (OUTLINE_PX + 2 + 1) // 2      # the outline with casing reaches this far from the object
CLEAR_PX = RING_OUT + 1     # badges keep this far from a small object's pixels (clear of its outline)
LEADER_CLEAR = RING_OUT + LEADER_PX // 2 + 2          # another leader with its casing keeps this far from it


def render_shape(shape) -> tuple:
    """(H, W) of the marked image for an image (or a mask of the image's size) of ``shape``, as ``render`` resizes it."""
    H, W = shape[:2]
    if max(H, W) > MAX_SIDE:
        f = MAX_SIDE / max(H, W)
        return int(round(H * f)), int(round(W * f))
    return H, W


def _badge_geom(text: str):
    th_ = max(1, int(round(BADGE_SCALE * 1.6)))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, BADGE_SCALE, th_)
    return tw, th, base, max(3, int(4 * BADGE_SCALE)), th_


def badge_size(text: str) -> tuple:
    """(w, h) of the pixels a badge covers (_badge's filled rectangle includes both end pixels)."""
    tw, th, base, pad, _ = _badge_geom(text)
    return tw + 2 * pad + 1, th + base + 2 * pad + 1


def reference_rect(xy, text: str, shape) -> tuple:
    """The box (x0, y0, x1, y1), x1 and y1 exclusive, that _badge covers when centred on ``xy``."""
    tw, th, base, pad, _ = _badge_geom(text)
    x = int(np.clip(xy[0] - tw // 2 - pad, 0, shape[1] - tw - 2 * pad - 1))
    y = int(np.clip(xy[1] - th // 2 - pad, 0, shape[0] - th - base - 2 * pad - 1))
    w, h = badge_size(text)
    return x, y, x + w, y + h


def _badge_at(img: np.ndarray, rect, text: str, color) -> None:
    """_badge with its box at ``rect``."""
    tw, th, base, pad, th_ = _badge_geom(text)
    x, y, w, h = rect[0], rect[1], tw + 2 * pad, th + base + 2 * pad
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 0), -1)
    cv2.rectangle(img, (x + 1, y + 1), (x + w - 1, y + h - 1), color, -1)
    lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    fg = (0, 0, 0) if lum > 150 else (255, 255, 255)
    cv2.putText(img, text, (x + pad, y + pad + th), cv2.FONT_HERSHEY_DUPLEX, BADGE_SCALE, fg, th_, cv2.LINE_AA)


def _count(crop: np.ndarray, bb, r) -> int:
    """pixels of ``crop`` (a mask cut to its box ``bb``) inside the box ``r``."""
    x0, y0, x1, y1 = max(bb[0], r[0]), max(bb[1], r[1]), min(bb[2], r[2]), min(bb[3], r[3])
    if x0 >= x1 or y0 >= y1:
        return 0
    return int(crop[y0 - bb[1]:y1 - bb[1], x0 - bb[0]:x1 - bb[0]].sum())


def _shared(a: np.ndarray, ab, b: np.ndarray, bb) -> int:
    """pixels set in both cut masks ``a`` (box ``ab``) and ``b`` (box ``bb``)."""
    x0, y0, x1, y1 = max(ab[0], bb[0]), max(ab[1], bb[1]), min(ab[2], bb[2]), min(ab[3], bb[3])
    if x0 >= x1 or y0 >= y1:
        return 0
    return int((a[y0 - ab[1]:y1 - ab[1], x0 - ab[0]:x1 - ab[0]] & b[y0 - bb[1]:y1 - bb[1], x0 - bb[0]:x1 - bb[0]]).sum())


def _rsum(I: np.ndarray, r) -> int:
    return int(I[r[3], r[2]] - I[r[1], r[2]] - I[r[3], r[0]] + I[r[1], r[0]])


def _disk(px: int):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))


def _resized(mask: np.ndarray, shape) -> np.ndarray:
    m = mask.astype(np.uint8)
    if m.shape[:2] != tuple(shape):
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return m


def _grown(m: np.ndarray, bb, px: int, shape) -> tuple:
    """(cut mask grown by ``px``, its box) from the full-size uint8 mask ``m`` with box ``bb``."""
    H, W = shape
    gb = (max(0, bb[0] - px), max(0, bb[1] - px), min(W, bb[2] + px), min(H, bb[3] + px))
    return cv2.dilate(m[gb[1]:gb[3], gb[0]:gb[2]], _disk(px)).astype(bool), gb


class _Obj:
    """One mask at the marked image's size: box, pixels, the reference badge place, whether it is small, the ring
    around it."""

    def __init__(self, i: int, m: np.ndarray, thing: bool, rank: int):
        shape = m.shape
        self.id, self.text, self.thing, self.rank = i, str(i), thing, rank
        ys, xs = np.nonzero(m)
        self.bb = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        self.crop = m[self.bb[1]:self.bb[3], self.bb[0]:self.bb[2]].astype(bool)
        self.area = int(self.crop.sum())
        self.point = _label_point(m)
        self.ref = reference_rect(self.point, self.text, shape)
        self.small = _count(self.crop, self.bb, self.ref) > SMALL_SHARE * self.area
        self.dil, self.dbb = _grown(m, self.bb, CLEAR_PX, shape)            # badges keep out (small objects)
        self.occ, self.obb = _grown(m, self.bb, LEADER_CLEAR, shape)        # leaders keep out
        g, self.rbb = _grown(m, self.bb, RING_W, shape)
        own = np.zeros_like(g)
        own[self.bb[1] - self.rbb[1]:self.bb[3] - self.rbb[1], self.bb[0] - self.rbb[0]:self.bb[2] - self.rbb[0]] = self.crop
        self.ring = g & ~own
        self.ring_n = max(1, int(self.ring.sum()))
        cnts, _ = cv2.findContours(self.crop.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        self.edge = np.concatenate([k.reshape(-1, 2) for k in cnts]).astype(np.float64) + (self.bb[0], self.bb[1])
        self._interior = None

    def interior(self) -> list:
        """[(point, depth)]: the deepest point first (the reference's place), then other deep points at least 8 px apart."""
        if self._interior is None:
            d = cv2.distanceTransform(np.pad(self.crop, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
            ys, xs = np.nonzero(d >= 2)
            dv = d[ys, xs]
            idx = np.lexsort((xs, ys, -dv))
            idx = idx[::max(1, len(idx) // 4000)]
            pts = [(self.point, float(d.max()))]
            for k in idx:
                p = (int(xs[k]) + self.bb[0], int(ys[k]) + self.bb[1])
                if all(abs(p[0] - q[0][0]) + abs(p[1] - q[0][1]) >= 8 for q in pts):
                    pts.append((p, float(dv[k])))
                    if len(pts) >= 60:
                        break
            self._interior = pts
        return self._interior


def surrounds(small: _Obj, other: _Obj) -> bool:
    """Rule 2 conflict: ``other``'s mask covers at least RING_SHARE of the RING_W px ring around the small object."""
    return _shared(small.ring, small.rbb, other.crop, other.bb) >= RING_SHARE * small.ring_n


def _conflict(a: _Obj, b: _Obj) -> str | None:
    """Why two masks may not share a marked image apart from overlap (the crowding rule), else None. A mask whose fill
    surrounds a small object may share its image."""
    if a.small and b.small and _box_gap(a.bb, b.bb) < SMALL_GAP:
        return "crowded"
    return None


def _maps(shape, objs: dict, members, placed: dict, skip: int) -> dict:
    """What a badge (and its leader) of ``skip`` must avoid in one marked image: other badges (grown by BADGE_GAP),
    other small masks (grown by CLEAR_PX; for the leader by LEADER_CLEAR), other leaders with casing; and what it
    should avoid: other masks (objects, background regions). Integral images, raw maps for lines."""
    H, W = shape
    mp = {k: np.zeros((H, W), np.uint8) for k in ("badge", "small", "thing", "stuff", "lead", "occ")}
    for j in members:
        if j == skip or j not in objs:
            continue
        o = objs[j]
        if o.small:
            mp["small"][o.dbb[1]:o.dbb[3], o.dbb[0]:o.dbb[2]] |= o.dil.astype(np.uint8)
            mp["occ"][o.obb[1]:o.obb[3], o.obb[0]:o.obb[2]] |= o.occ.astype(np.uint8)
        mp["thing" if o.thing else "stuff"][o.bb[1]:o.bb[3], o.bb[0]:o.bb[2]] |= o.crop.astype(np.uint8)
    for j, b in placed.items():
        if j == skip:
            continue
        r = b["rect"]
        mp["badge"][max(0, r[1] - BADGE_GAP):r[3] + BADGE_GAP, max(0, r[0] - BADGE_GAP):r[2] + BADGE_GAP] = 1
        if b["leader"]:
            cv2.line(mp["lead"], tuple(b["leader"][0]), tuple(b["leader"][1]), 1, LEADER_PX + 2 + 2 * BADGE_GAP)
    out = {k: cv2.integral(v) for k, v in mp.items() if k != "occ"}
    out["badge_raw"], out["occ_raw"], out["lead_raw"] = mp["badge"], mp["occ"], mp["lead"]
    return out


def _leader(o: _Obj, r):
    """-> (line or None, length): from the badge box's nearest point to the object's nearest edge point, ending on the
    object's outline (OUTLINE_D px outside it). No line when the badge reaches the outline."""
    c = np.array([(r[0] + r[2] - 1) / 2, (r[1] + r[3] - 1) / 2])
    p = o.edge[int(np.argmin(((o.edge - c) ** 2).sum(1)))]
    q = np.array([min(max(p[0], r[0]), r[2] - 1), min(max(p[1], r[1]), r[3] - 1)])
    L = float(np.hypot(*(q - p)))
    if L <= OUTLINE_D + 2:
        return None, L
    end = p + (q - p) / L * OUTLINE_D
    return [[int(q[0]), int(q[1])], [int(round(end[0])), int(round(end[1]))]], L


def line_pixels(line, shape) -> tuple:
    """(ys, xs) of the pixels a leader with its casing covers."""
    m = np.zeros(shape, np.uint8)
    cv2.line(m, tuple(line[0]), tuple(line[1]), 1, LEADER_PX + 2)
    return np.nonzero(m)


def _outside_rects(o: _Obj, w: int, h: int, shape):
    """Badge boxes around the object's grown box: N_ANGLES directions at each distance in GAPS, nearest first."""
    H, W = shape
    x0, y0, x1, y1 = o.dbb
    cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    seen = set()
    for g in GAPS:
        for a in range(N_ANGLES):
            t = 2 * math.pi * a / N_ANGLES - math.pi / 2          # starts straight above, clockwise
            dx, dy = math.cos(t), math.sin(t)
            need = [(hw + w / 2 + g) / abs(dx)] if abs(dx) > 1e-9 else []
            need += [(hh + h / 2 + g) / abs(dy)] if abs(dy) > 1e-9 else []
            s = min(need)
            rx = int(round(cx + s * dx - w / 2))
            ry = int(round(cy + s * dy - h / 2))
            if rx < 0 or ry < 0 or rx + w > W or ry + h > H or (rx, ry) in seen:
                continue
            seen.add((rx, ry))
            yield (rx, ry, rx + w, ry + h), g


def _cover(M: dict, r) -> float:
    return _rsum(M["thing"], r) + STUFF_WEIGHT * _rsum(M["stuff"], r)


def _place_one(o: _Obj, shape, M: dict):
    """The cheapest badge place of ``o`` that meets rules 1 to 3; None when there is none."""
    w, h = badge_size(o.text)
    best = None
    if not o.small:                                       # on the object: the deepest point, else another deep point
        dmax = o.interior()[0][1]
        for p, d in o.interior():
            r = reference_rect(p, o.text, shape)
            if _rsum(M["badge"], r) or _rsum(M["small"], r) or _rsum(M["lead"], r) or \
                    _count(o.crop, o.bb, r) > SMALL_SHARE * o.area:
                continue
            cost = _cover(M, r) + 0.5 * (dmax - d)
            if best is None or cost < best[0]:
                best = (cost, r)
            if cost == 0:
                break
        if best is not None:
            return {"rect": list(best[1]), "inside": True, "leader": None, "small": False}
    for r, g in _outside_rects(o, w, h, shape):          # outside, with a leader line
        if _rsum(M["badge"], r) or _rsum(M["small"], r) or _rsum(M["lead"], r) or _count(o.dil, o.dbb, r):
            continue
        line, L = _leader(o, r)
        if line:
            ys, xs = line_pixels(line, shape)
            if M["occ_raw"][ys, xs].any() or M["badge_raw"][ys, xs].any() or M["lead_raw"][ys, xs].any():
                continue                                  # a leader crosses no small mask, badge or other leader
        cost = _cover(M, r) + 3.0 * L
        if best is None or cost < best[0]:
            best = (cost, r, line)
    if best is None:
        return None
    return {"rect": list(best[1]), "inside": False, "leader": best[2], "small": o.small}


def _place_all(objs: dict, ids, shape):
    """Badges of one marked image from scratch: small objects first (smallest first), then the rest in presentation
    order. None when some badge has no place."""
    placed = {}
    for j in sorted((j for j in ids if j in objs), key=lambda j: (not objs[j].small, objs[j].area if objs[j].small else 0,
                                                                  objs[j].rank)):
        b = _place_one(objs[j], shape, _maps(shape, objs, ids, placed, j))
        if b is None:
            return None
        placed[j] = b
    return placed


def _breaks(o: _Obj, placed: dict, shape) -> bool:
    """Whether adding ``o`` breaks a badge or leader already placed: only a small ``o`` can (a badge or leader on it)."""
    if not o.small:
        return False
    for b in placed.values():
        if _count(o.dil, o.dbb, b["rect"]):
            return True
        if b["leader"]:
            ys, xs = line_pixels(b["leader"], shape)
            inb = (xs >= o.obb[0]) & (xs < o.obb[2]) & (ys >= o.obb[1]) & (ys < o.obb[3])
            if o.occ[ys[inb] - o.obb[1], xs[inb] - o.obb[0]].any():
                return True
    return False


def _try_add(objs: dict, ids: list, placed: dict, i: int, shape):
    """Badges of the image ``ids`` + ``i``, keeping the placed ones when they still meet the rules, else placed anew."""
    o = objs.get(i)
    if o is None:
        return placed
    if not _breaks(o, placed, shape):
        b = _place_one(o, shape, _maps(shape, objs, ids + [i], placed, i))
        if b is not None:
            return {**placed, i: b}
    got = _place_all(objs, ids + [i], shape)
    if got is None and not ids:          # alone and still no place (a tiny image): the reference place, marked
        return {i: {"rect": list(o.ref), "inside": True, "leader": None, "small": o.small, "fallback": True}}
    return got


def _box_gap(a, b) -> float:
    dx = max(0, b[0] - a[2], a[0] - b[2])
    dy = max(0, b[1] - a[3], a[1] - b[3])
    return math.hypot(dx, dy)


def _assign(objs, seq, K, apart, near, shape):
    """Greedy assignment into K images: each mask (in ``seq``) to the image with the fewest of its neighbours, then the
    fewest masks, then the lowest index, among those holding nothing it must stay apart from and where all badges
    and leaders still have a place. None when some mask fits no image."""
    images, placed = [[] for _ in range(K)], [{} for _ in range(K)]
    for i in seq:
        for k in sorted(range(K), key=lambda k: (sum(j in near[i] for j in images[k]), len(images[k]), k)):
            if apart[i] & set(images[k]):
                continue
            got = _try_add(objs, images[k], placed[k], i, shape)
            if got is not None:
                images[k].append(i)
                placed[k] = got
                break
        else:
            return None
    return images, placed


def _clique(apart: dict, order: list) -> int:
    """Size of a clique of the must-stay-apart graph found greedily: no fewer images are possible."""
    best = 1 if order else 0
    for v in order:
        c = [v]
        for u in sorted(apart[v], key=lambda u: (-len(apart[u]), order.index(u))):
            if all(u in apart[x] for x in c):
                c.append(u)
        best = max(best, len(c))
    return best


def spread_layout(masks: dict, is_thing: dict) -> tuple:
    """-> ([[ids of marked image 1], ...], {id: colour}, [{id: badge} per marked image]); badge = {rect, inside,
    leader, small} at the marked image's size. The number of images is the smallest K, from a lower bound up, for
    which the greedy assignment places every mask."""
    order = presentation_order(masks, is_thing)
    colours = {i: PALETTE[k % len(PALETTE)] for k, i in enumerate(order)}
    if not order:
        return [], colours, []
    rank = {i: k for k, i in enumerate(order)}
    shape = render_shape(masks[order[0]].shape)
    objs = {}
    for i in order:
        m = _resized(masks[i], shape)
        if m.any():                                       # a mask gone at this size is not drawn (as in reference)
            objs[i] = _Obj(i, m, bool(is_thing.get(i, True)), rank[i])
    boxes = {}
    for i in order:
        ys, xs = np.nonzero(masks[i])
        boxes[i] = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    apart = {i: set() for i in order}
    for a in range(len(order)):
        for b in range(a + 1, len(order)):
            i, j = order[a], order[b]
            if (_box_gap(boxes[i], boxes[j]) == 0 and overlaps(masks[i], masks[j])) or \
                    (i in objs and j in objs and _box_gap(objs[i].bb, objs[j].bb) < max(RING_W + 1, SMALL_GAP)
                     and _conflict(objs[i], objs[j])):
                apart[i].add(j)
                apart[j].add(i)
    near = {i: {j for j in objs if j != i and _box_gap(objs[i].bb, objs[j].bb) < NEAR_PX} for i in objs}
    for i in order:
        near.setdefault(i, set())
    seq = sorted(order, key=lambda i: (-len(apart[i]), -len(near[i]), -int(i in objs and objs[i].small), rank[i]))
    K = max(1, _clique(apart, order))
    while (got := _assign(objs, seq, K, apart, near, shape)) is None:
        K += 1
    images, placed = got
    keep = sorted((k for k in range(K) if images[k]), key=lambda k: min(rank[i] for i in images[k]))
    return ([sorted(images[k], key=rank.get) for k in keep], colours, [placed[k] for k in keep])


def render_spread(img: np.ndarray, masks: dict, ids: list, colours: dict, badges: dict) -> np.ndarray:
    """One marked image of layout ``spread``: larger masks filled and outlined as the reference draws them; a small
    object not filled, its outline outside it (colour over a dark casing) and its own pixels left as in the image;
    leader lines (colour over a black casing); badges last."""
    H, W = render_shape(img.shape)
    if (H, W) != img.shape[:2]:
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    out, fill = img.copy(), img.copy()
    small, rings = np.zeros((H, W), bool), []
    for i in ids:
        if i in badges and badges[i]["small"]:
            m = _resized(masks[i], (H, W))
            small |= m.astype(bool)
            cnts, _ = cv2.findContours(cv2.dilate(m, _disk(OUTLINE_D)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            rings.append((cnts, colours[i]))
    for i in ids:
        m = _resized(masks[i], (H, W))
        if not m.any() or (i in badges and badges[i]["small"]):
            continue
        fill[m.astype(bool) & ~small] = colours[i]
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, colours[i], CONTOUR_PX, cv2.LINE_AA)
    out = cv2.addWeighted(fill, ALPHA, out, 1 - ALPHA, 0)
    for i in ids:
        if i in badges and badges[i]["leader"]:
            a, b = (tuple(p) for p in badges[i]["leader"])
            cv2.line(out, a, b, (0, 0, 0), LEADER_PX + 2, cv2.LINE_AA)
            cv2.line(out, a, b, colours[i], LEADER_PX, cv2.LINE_AA)
    for cnts, c in rings:                                 # on top of any larger mask's contour
        cv2.drawContours(out, cnts, -1, (0, 0, 0), OUTLINE_PX + 2, cv2.LINE_AA)
        cv2.drawContours(out, cnts, -1, c, OUTLINE_PX, cv2.LINE_AA)
    out[small] = img[small]                               # a small object's own pixels stay as in the image
    for i in ids:
        if i in badges:
            _badge_at(out, badges[i]["rect"], str(i), colours[i])
    return out


def reference_badges(masks: dict, ids: list) -> dict:
    """{id: badge box} as ``render`` (layout reference) places them in one marked image, for measuring."""
    out = {}
    for i in ids:
        if not masks[i].any():
            continue
        shape = render_shape(masks[i].shape)
        m = _resized(masks[i], shape)
        if m.any():
            out[i] = reference_rect(_label_point(m), str(i), shape)
    return out


def objects(masks: dict) -> dict:
    """{id: _Obj} at the marked image's size (masks gone at that size left out), for measuring."""
    out = {}
    for i, mk in masks.items():
        m = _resized(mk, render_shape(mk.shape))
        if m.any():
            out[i] = _Obj(i, m, True, 0)
    return out


def is_small(mask: np.ndarray, i: int) -> bool:
    """Rule 1 test at the marked image's size: the reference badge would cover more than SMALL_SHARE of the mask."""
    o = objects({i: mask}).get(i)
    return bool(o and o.small)


def ensure(out_dir: Path, image_path: Path, masks: dict, signature: str, is_thing: dict | None = None,
           layout: str = "reference") -> dict:
    """Cached render. -> {marks_version, signature, layers: [[ids]], files: [{ids, path, sha256}]}; layout ``spread``
    adds each file's badges ({id: {rect, inside, leader, small}})."""
    if layout not in LAYOUTS:
        raise ValueError(f"marks_layout must be one of {LAYOUTS}; got {layout!r}")
    if layout == "spread":
        return _ensure_spread(Path(out_dir), image_path, masks, signature, is_thing or {})
    out_dir = Path(out_dir)
    meta_p = out_dir / "MARKS.json"
    lay, colours = layers(masks, is_thing or {}) if masks else ([], {})
    want = {"marks_version": MARKS_VERSION, "signature": signature, "layers": lay}
    if meta_p.exists():
        try:
            got = json.loads(meta_p.read_text(encoding="utf-8"))
            if {k: got.get(k) for k in want} == want and all(Path(f["path"]).exists() and sha256_file(f["path"]) == f["sha256"]
                                                             for f in got["files"]):
                return got
        except (ValueError, OSError, KeyError):
            pass
    out_dir.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    files = []
    for k, ids in enumerate(lay):
        p = out_dir / f"marks_{k + 1}.jpg"
        cv2.imwrite(str(p), render(img, masks, ids, colours), [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        files.append({"ids": ids, "path": str(p), "sha256": sha256_file(p)})
    got = {**want, "files": files}
    meta_p.write_text(json.dumps(got), encoding="utf-8")
    return got


def _ensure_spread(out_dir: Path, image_path: Path, masks: dict, signature: str, is_thing: dict) -> dict:
    meta_p = out_dir / "MARKS.json"
    lay, colours, badges = spread_layout(masks, is_thing) if masks else ([], {}, [])
    want = {"marks_version": SPREAD_VERSION, "signature": signature, "layers": lay}
    if meta_p.exists():
        try:
            got = json.loads(meta_p.read_text(encoding="utf-8"))
            if {k: got.get(k) for k in want} == want and all(Path(f["path"]).exists() and sha256_file(f["path"]) == f["sha256"]
                                                             for f in got["files"]):
                return got
        except (ValueError, OSError, KeyError):
            pass
    out_dir.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    files = []
    for k, ids in enumerate(lay):
        p = out_dir / f"marks_{k + 1}.jpg"
        cv2.imwrite(str(p), render_spread(img, masks, ids, colours, badges[k]), [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        files.append({"ids": ids, "path": str(p), "sha256": sha256_file(p),
                      "badges": {str(i): b for i, b in badges[k].items()}})
    got = {**want, "layout": "spread", "files": files}
    meta_p.write_text(json.dumps(got), encoding="utf-8")
    return got


def blocks(image_path: Path, drawn: dict) -> list:
    """Request blocks: the original image, then each marked image, each with a line saying what it is."""
    out = [{"type": "text", "text": "Image 1: The original image."},
           {"type": "image", "path": str(image_path), "sha256": sha256_file(image_path), "role": "A"}]
    n = len(drawn["files"])
    for k, f in enumerate(drawn["files"]):
        which = f" (marked image {k + 1} of {n})" if n > 1 else ""
        out += [{"type": "text", "text": f"Image {k + 2}: The same image with objects marked and numbered{which}; "
                                         f"objects shown: {', '.join(str(i) for i in f['ids'])}."},
                {"type": "image", "path": f["path"], "sha256": f["sha256"], "role": f"M{k + 1}"}]
    return out
