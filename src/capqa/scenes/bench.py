"""Bench sets: a frozen YAML ``configs/bench/<bench_id>.yaml`` with a list of image ids (``dev_image_ids``) and the
pinned inputs of the scene builder; ``build`` turns it into scene records under ``data/scenes/<bench_id>/dev/``.

    python -m capqa.scenes.bench build <bench_id>
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..paths import Layout
from ..util import now_iso, read_json, read_yaml, sha256_file, sha256_text, write_json, write_jsonl
from . import validate_scene
from .pancap import CoconutPancapBuilder

BUILDERS = {"concor_coconut_pancap": CoconutPancapBuilder}


def sample_order(seed: int, image_ids) -> list:
    """Image ids sorted by sha256("<seed>:<image_id>") (ties by id): the seeded order every sample is taken from."""
    return sorted(image_ids, key=lambda i: (sha256_text(f"{seed}:{i}"), i))


def load_bench(root: Path, bench_id: str) -> dict:
    return read_yaml(Layout(root).bench_config(bench_id))


def check_inputs(root: Path, cfg: dict) -> None:
    """Every ``<name>_sha256`` of the bench set's inputs must match the file ``<name>`` names."""
    for k, want in (cfg.get("inputs") or {}).items():
        if k.endswith("_sha256"):
            p = Path(root) / cfg["inputs"][k[:-7]]
            if not p.is_file():
                raise SystemExit(f"input {k[:-7]} missing: {p} (see scripts/download_sources.py)")
            if sha256_file(p) != want:
                raise SystemExit(f"{k[:-7]} checksum differs from the frozen bench set {cfg.get('bench_set_id')}")


def build(root: Path, bench_id: str, set_name: str = "dev", note: str | None = None) -> dict:
    """Scene records of one set of a bench set -> data/scenes/<bench_id>/<set>/scenes.jsonl and build_manifest.json.
    Each scene is validated and its image size checked against the annotation; invalid scenes are listed, not
    written. Images go to data/cache/<dataset>/images/ (files already there are not fetched again)."""
    from PIL import Image

    lay = Layout(root)
    cfg = load_bench(root, bench_id)
    check_inputs(lay.root, cfg)
    b = BUILDERS[cfg["dataset"]](lay.root, cfg.get("inputs") or {})
    ids = [str(i) for i in cfg[f"{set_name}_image_ids"]]
    scenes, stats = b.build(ids, lay.image_dir(cfg["dataset"]))
    rows, bad, images = [], [], {}
    for s in scenes:
        e = validate_scene(s)
        p = lay.root / s["image"]["local_path"]
        with Image.open(p) as im:
            if im.size != (s["image"]["width"], s["image"]["height"]):
                e.append(f"image size {im.size} != annotation {(s['image']['width'], s['image']['height'])}")
        if e:
            bad.append({"scene_id": s["scene_id"], "errors": e})
            continue
        images[s["image"]["image_id"]] = sha256_file(p)
        rows.append(s)
    out = lay.scenes(bench_id, set_name)
    write_jsonl(out, rows)
    man_p = lay.bench_build_manifest(bench_id)
    manifest = read_json(man_p) if man_p.exists() else {}
    manifest.update({"bench_set_id": bench_id, "built_at": now_iso(), **({"note": note} if note else {})})
    manifest.setdefault("sets", {})[set_name] = {"requested": len(ids), "scenes": len(rows), "invalid": bad,
                                                  "scenes_sha256": sha256_file(out), "image_sha256": images,
                                                  "builder_stats": stats}
    write_json(man_p, manifest)
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m capqa.scenes.bench")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pb = sub.add_parser("build", help="build the scene records of a bench set")
    pb.add_argument("bench_id")
    pb.add_argument("--set", default="dev")
    a = ap.parse_args(argv)
    man = build(Path.cwd(), a.bench_id, a.set)
    s = man["sets"][a.set]
    st = s["builder_stats"]
    print(f"{a.bench_id}/{a.set}: {s['scenes']} of {s['requested']} scenes, invalid {len(s['invalid'])}; images "
          f"downloaded {st['images_downloaded']}, copied {st['images_copied']}, cached {st['images_cached']}, "
          f"errors {len(st['image_errors'])}")
    return 0 if not s["invalid"] and s["scenes"] == s["requested"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
