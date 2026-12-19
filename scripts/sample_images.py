"""Stratified image sample of coconut_pancap train: 3 x 3 cells of (number of masks) x (caption words), n images per
cell, frozen as a bench set and built into scene records (no model call).

    python scripts/sample_images.py [--bench concor_coconut_pancap_v92] [--per-cell 6]

1. Measures, read with pyarrow ``iter_batches`` from the columns image_key, image_id, caption and segments_json only:
   n_masks = entries of segments_json (every mask of the image), n_words = whitespace-separated words of the caption.
   The image id is the stem of image_key (checked to equal the image_id column; one row per image).
2. Cells: n_masks <= 6 / 7-12 / > 12 crossed with n_words <= 45 / 46-70 / > 70. Excluded first: every dev and held-out
   image of the bench set concor_coconut_pancap_v1 and every dev image of concor_coconut_pancap_v91 (images used
   before). In each cell the ids are sorted by sha256("<seed>:<image_id>") (``sample_order``) and the first
   ``--per-cell`` are taken; no other filter.
3. Freeze: configs/bench/<bench>.yaml (dev_image_ids in cell order, masks bin first, then words bin; no held-out
   images). An existing file is never rewritten: its ids must equal the new selection, else the script stops.
4. Build: ``capqa.scenes.bench.build`` (dev only) -> data/scenes/<bench>/dev/scenes.jsonl and build_manifest.json.
   Images go to data/cache/<dataset>/images/ (files already there are not fetched again).
5. configs/bench/<bench>_sample.json: seed, edges, per cell the population (before and after the exclusions) and the
   chosen images; per image n_masks, n_words, cell, the listed objects under ``tags.build(all_masks=True)`` and the
   objects the caption names (``tags.build`` without all_masks).

Inputs: the files named in the bench set's ``inputs`` (see scripts/download_sources.py), checked by sha256.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from capqa import tags
from capqa.paths import Layout
from capqa.scenes import load_scenes
from capqa.scenes.bench import build, check_inputs, load_bench, sample_order
from capqa.scenes.pancap import CoconutPancapBuilder
from capqa.util import now_iso, sha256_file, write_json, write_yaml

ROOT = Path.cwd()
DATASET = "concor_coconut_pancap"
SEED = 20261207
MASK_EDGES = (6, 12)          # <= 6 / 7-12 / > 12
WORD_EDGES = (45, 70)         # <= 45 / 46-70 / > 70
MASK_BINS, WORD_BINS = ("m<=6", "m7-12", "m>12"), ("w<=45", "w46-70", "w>70")
EXCLUDE = (("concor_coconut_pancap_v1", ("dev", "heldout")), ("concor_coconut_pancap_v91", ("dev",)))


def bin_of(v: int, edges: tuple) -> int:
    return 0 if v <= edges[0] else 1 if v <= edges[1] else 2


def measures(parquet: Path) -> dict:
    """-> {image_id: (n_masks, n_words)} over the whole file, batch by batch."""
    out = {}
    f = pq.ParquetFile(parquet)
    for b in f.iter_batches(batch_size=4096, columns=["image_key", "image_id", "caption", "segments_json"]):
        for key, iid, cap, seg in zip(*(b.column(c).to_pylist() for c in ("image_key", "image_id", "caption", "segments_json"))):
            stem = Path(key).stem
            if stem != str(iid):
                raise SystemExit(f"image_key {key} and image_id {iid} differ")
            if stem in out:
                raise SystemExit(f"image {stem} has more than one row")
            out[stem] = (len(json.loads(seg or "[]")), len((cap or "").split()))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="concor_coconut_pancap_v92")
    ap.add_argument("--per-cell", type=int, default=6)
    a = ap.parse_args(argv)
    per_cell = a.per_cell
    lay = Layout(ROOT)
    B = CoconutPancapBuilder
    inputs = dict(B.DEFAULT_INPUTS)
    for k, v in list(inputs.items()):                # every local input pinned by its sha256
        if (lay.root / v).is_file():
            inputs[k + "_sha256"] = sha256_file(lay.root / v)
        else:
            raise SystemExit(f"input {k} missing: {lay.root / v} (see scripts/download_sources.py)")

    m = measures(lay.root / inputs["parquet"])        # 1. measures
    used = set()
    for bid, sets in EXCLUDE:
        old = load_bench(ROOT, bid)
        for s in sets:
            used |= {str(i) for i in old.get(f"{s}_image_ids") or []}
    cells = {(i, j): [] for i in range(3) for j in range(3)}
    before = Counter()
    for iid, (nm, nw) in m.items():
        c = (bin_of(nm, MASK_EDGES), bin_of(nw, WORD_EDGES))
        before[c] += 1
        if iid not in used:
            cells[c].append(iid)
    chosen = {c: sample_order(SEED, ids)[:per_cell] for c, ids in cells.items()}      # 2. per cell
    if any(len(v) < per_cell for v in chosen.values()):
        raise SystemExit(f"a cell has fewer than {per_cell} images")
    dev = [i for c in sorted(chosen) for i in chosen[c]]
    n_excluded = sum(1 for i in m if i in used)

    out = lay.bench_config(a.bench)                   # 3. freeze
    cmd = f"python scripts/sample_images.py --bench {a.bench}" + (f" --per-cell {per_cell}" if per_cell != 6 else "")
    if out.exists():
        if [str(i) for i in load_bench(ROOT, a.bench)["dev_image_ids"]] != dev:
            raise SystemExit(f"{out} exists with other ids; bench sets are frozen")
        print(f"{out.relative_to(ROOT)} exists with the same {len(dev)} ids; not rewritten")
    else:
        cfg = {"bench_set_id": a.bench, "dataset": DATASET, "config": B.config, "split": B.split,
               "source_version": B.source_version, "inputs": inputs,
               "sampling": {
                   "seed": SEED, "population": len(m),
                   "method": ("stratified: every image goes to one of 3 x 3 cells by n_masks and n_words; within each cell the "
                              "image ids are sorted by sha256('<seed>:<image_id>') and the first n_per_cell go to dev; no "
                              "other filter. dev_image_ids lists the cells in order (masks bin, then words bin)"),
                   "measures": {"n_masks": "number of entries of segments_json (every mask of the image)",
                                "n_words": "number of whitespace-separated words of caption"},
                   "cells": {"n_masks": ["<= 6", "7-12", "> 12"], "n_words": ["<= 45", "46-70", "> 70"]},
                   "n_per_cell": per_cell, "n_dev": len(dev), "n_heldout": 0,
                   "excluded_bench_sets": [f"{b} ({' + '.join(s)})" for b, s in EXCLUDE], "n_excluded": n_excluded,
                   "excluded_note": "the listed images of excluded_bench_sets are removed from the population first"},
               "frozen_at": now_iso(), "command": cmd, "dev_image_ids": dev, "heldout_image_ids": []}
        write_yaml(out, cfg, f"# Bench set, frozen: never edit; make a new bench id instead.\n"
                             f"# Stratified sample (3 x 3 cells of masks x caption words, {per_cell} per cell); no held-out images.")
    cfg = load_bench(ROOT, a.bench)
    assert [str(i) for i in cfg["dev_image_ids"]] == dev and cfg["heldout_image_ids"] == []
    check_inputs(lay.root, cfg)

    img_dir = lay.image_dir(cfg["dataset"])           # 4. build, dev only
    have = {p.name for p in img_dir.glob("*")} if img_dir.exists() else set()
    man = build(ROOT, a.bench, "dev", note=f"dev set ({len(dev)} images, no held-out set) built by scripts/sample_images.py")
    added = [p for p in img_dir.glob("*") if p.name not in have]
    rows = list(load_scenes(lay.scenes(a.bench, "dev")))
    dev_man = man["sets"]["dev"]

    by = {str(s["image"]["image_id"]): s for s in rows}     # 5. sample report
    per_image = []
    for c in sorted(chosen):
        for iid in chosen[c]:
            s = by.get(iid)
            per_image.append({"image_id": iid, "n_masks": m[iid][0], "n_words": m[iid][1],
                              "cell": f"{MASK_BINS[c[0]]} x {WORD_BINS[c[1]]}",
                              "listed_objects_all_masks": len(tags.build(s, all_masks=True)["objects"]) if s else None,
                              "caption_objects": len(tags.build(s)["objects"]) if s else None})
    rep = {"bench_set": a.bench, "seed": SEED, "per_cell": per_cell, "population": len(m), "n_excluded": n_excluded,
           "excluded": [f"{b} ({' + '.join(s)})" for b, s in EXCLUDE],
           "edges": {"n_masks": {"bins": list(MASK_BINS), "upper": list(MASK_EDGES)},
                     "n_words": {"bins": list(WORD_BINS), "upper": list(WORD_EDGES)}},
           "measures": {"n_masks": "entries of segments_json", "n_words": "whitespace-separated words of caption"},
           "cells": [{"cell": f"{MASK_BINS[c[0]]} x {WORD_BINS[c[1]]}", "population_before_exclusion": before[c],
                      "population_after_exclusion": len(cells[c]), "chosen": chosen[c]} for c in sorted(chosen)],
           "images": per_image,
           "build": {"scenes": dev_man["scenes"], "invalid": dev_man["invalid"], "builder_stats": dev_man["builder_stats"],
                     "new_image_files": len(added), "new_image_bytes": sum(p.stat().st_size for p in added)},
           "command": cmd}
    write_json(lay.bench_sample(a.bench), rep)
    for c in rep["cells"]:
        print(f"{c['cell']:16s} before {c['population_before_exclusion']:6d} after {c['population_after_exclusion']:6d}  {c['chosen']}")
    st = dev_man["builder_stats"]
    print(f"scenes {dev_man['scenes']}, invalid {len(dev_man['invalid'])}; images downloaded {st['images_downloaded']}, "
          f"copied {st['images_copied']}, cached {st['images_cached']}, errors {len(st['image_errors'])}; new files "
          f"{len(added)} ({rep['build']['new_image_bytes']} bytes)")
    print(f"-> {out.relative_to(ROOT)}, {lay.scenes(a.bench, 'dev').relative_to(ROOT)}, "
          f"{lay.bench_sample(a.bench).relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
