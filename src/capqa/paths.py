"""On-disk layout of a project checkout. All paths are relative to the project root (the current directory when a
command runs). ``data/`` is never committed."""
from __future__ import annotations

from pathlib import Path


class Layout:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()

    # --- configs (committed)
    def bench_config(self, bench_id: str) -> Path:
        return self.root / "configs" / "bench" / f"{bench_id}.yaml"

    def bench_sample(self, bench_id: str) -> Path:
        """Per-image measures of a sampled bench set (written by scripts/sample_images.py)."""
        return self.root / "configs" / "bench" / f"{bench_id}_sample.json"

    # --- data (never committed)
    def cache_dir(self, dataset: str) -> Path:
        return self.root / "data" / "cache" / dataset

    def image_dir(self, dataset: str) -> Path:
        return self.cache_dir(dataset) / "images"

    def marks_dir(self, dataset: str) -> Path:
        return self.cache_dir(dataset) / "marks"

    def scenes(self, bench_id: str, set_name: str) -> Path:
        return self.root / "data" / "scenes" / bench_id / set_name / "scenes.jsonl"

    def bench_build_manifest(self, bench_id: str) -> Path:
        return self.root / "data" / "scenes" / bench_id / "build_manifest.json"

    def run_dir(self, run_id: str) -> Path:
        return self.root / "data" / "runs" / run_id

    def model_cache(self) -> Path:
        return self.root / "data" / "model_cache.sqlite"

    def model_ledger(self) -> Path:
        return self.root / "data" / "model_ledger.jsonl"

    def demo_dir(self, run_id: str) -> Path:
        return self.root / "data" / "demo" / run_id
