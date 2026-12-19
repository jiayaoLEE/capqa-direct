"""Shared fixtures: a tiny synthetic scene (no real data) and a scripted provider (no network)."""
import json

import cv2
import numpy as np
import pytest
from pycocotools import mask as mu

from capqa.gateway import ProviderError

CAPTION = "A boy is walking on the road. There is a big green tree besides him. He is very happy. Two dogs follow."


def rle(x0, y0, x1, y1, size=(60, 80)):
    m = np.zeros(size, np.uint8)
    m[y0:y1, x0:x1] = 1
    r = mu.encode(np.asfortranarray(m))
    return {"size": list(size), "counts": r["counts"].decode()}


def span(text, ids, nth=0):
    start = -1
    for _ in range(nth + 1):
        start = CAPTION.index(text, start + 1)
    return {"char_span": [start, start + len(text)], "text": text, "object_ids": ids}


def make_scene(root, image_id="1"):
    img = root / "data" / "img.jpg"
    img.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(img), np.full((60, 80, 3), 127, np.uint8))
    objs = [("boy", rle(30, 20, 40, 45)), ("road", rle(0, 45, 80, 60)), ("tree", rle(55, 5, 75, 45)),
            ("dog1", rle(5, 30, 15, 40)), ("dog2", rle(16, 30, 26, 40)), ("unnamed", rle(0, 0, 10, 10))]
    return {"scene_id": f"t:{image_id}", "image": {"image_id": image_id, "local_path": "data/img.jpg", "width": 80, "height": 60},
            "objects": [{"object_id": k, "label": k, "mask": m} for k, m in objs],
            "texts": [{"kind": "caption", "text": CAPTION, "spans": [
                span("the road", ["road"]), span("A boy", ["boy"]), span("a big green tree", ["tree"]),
                span("him", ["boy"]), span("He", ["boy"]), span("Two dogs", ["dog1"]), span("Two dogs", ["dog2"])]}]}


@pytest.fixture
def scene(tmp_path):
    return make_scene(tmp_path)


class Scripted:
    """Stands in for a provider: the image call returns ``out``. ``seq``: the calls return these answers in order (the
    last one repeats). ``fail_if``: a call whose user prompt contains this text raises ProviderError."""
    name = "scripted"

    def __init__(self, out=None, seq=None, fail_if=None):
        self.requests = []
        self.out = out if out is not None else {"questions": []}
        self.seq = list(seq or [])
        self.fail_if = fail_if

    def available(self, cfg):
        return True, ""

    def complete(self, model, prompt, inputs):
        images = [b for b in inputs["content"] if b["type"] == "image"]
        self.requests.append({"prompt": prompt, "n_images": len(images), "system": inputs["content"][0]["text"],
                              "content": inputs["content"]})
        if self.fail_if and self.fail_if in prompt:
            raise ProviderError(f"scripted: HTTP 500 for {self.fail_if!r}")
        out = (self.seq.pop(0) if len(self.seq) > 1 else self.seq[0]) if self.seq else self.out
        return {"text": out if isinstance(out, str) else json.dumps(out), "usage": {}}
