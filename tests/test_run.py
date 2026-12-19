"""``python -m capqa.run`` in a scratch project root: the run files, the manifest, the dry run and a cache-only replay."""
import copy
import json

import yaml

from capqa import run as capqa_run
from capqa.gateway import PROVIDERS
from conftest import Scripted, make_scene
from test_pipeline import D_OBJ, D_YES, DIRECT_CFG


def _project(tmp_path):
    scene = make_scene(tmp_path)
    one = copy.deepcopy(scene)
    one["scene_id"], one["image"]["image_id"] = "t:2", "2"
    one["texts"][0]["spans"] = [s for s in one["texts"][0]["spans"] if s["object_ids"] == ["boy"]]
    one["objects"] = [o for o in one["objects"] if o["object_id"] == "boy"]
    (tmp_path / "configs/bench").mkdir(parents=True)
    (tmp_path / "configs/bench/b.yaml").write_text("dataset: ds\n")
    sp = tmp_path / "data/scenes/b/dev/scenes.jsonl"
    sp.parent.mkdir(parents=True)
    sp.write_text("".join(json.dumps(s) + "\n" for s in (scene, one)))
    role = {"provider": "scripted", "model": "m"}
    cfg = {"run_id": "dtest", "bench_set": "b", "set": "dev", **DIRECT_CFG, "yes_no_guess": True, "guesser": role,
           "reviewer": role, "models": {}}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))


def test_run_writes_its_files_and_counts(tmp_path, monkeypatch):
    """The run files, the manifest's direct block; an image with one listed object gets no call; the dry run calls no
    model; a cache-only replay gives the same files without calling the provider."""
    _project(tmp_path)
    sc = Scripted({"data_problems": [{"kind": "mask", "ids": [5], "quote": "", "why": "x"}], "questions": [D_OBJ, D_YES]},
                  {"guess": "no", "sure": True})
    monkeypatch.setitem(PROVIDERS, "scripted", sc)
    monkeypatch.chdir(tmp_path)
    assert capqa_run.main(["c.yaml", "--dry-run"]) == 0 and sc.requests == []
    dry = [json.loads(x) for x in (tmp_path / "data/runs/dtest/dry_run_inputs.jsonl").read_text().splitlines()]
    assert [r["direct_call"] for r in dry] == [True, False] and "{{" not in dry[0]["direct_user"] and dry[0]["direct_images"]
    assert capqa_run.main(["c.yaml"]) == 0
    run = tmp_path / "data/runs/dtest"
    assert sorted(p.name for p in run.iterdir()) == ["calls.jsonl", "data_problems.jsonl", "direct_questions.jsonl",
                                                     "dry_run_inputs.jsonl", "questions.jsonl", "run_manifest.json", "traces"]
    rows = [json.loads(x) for x in (run / "direct_questions.jsonl").read_text().splitlines()]
    probs = [json.loads(x) for x in (run / "data_problems.jsonl").read_text().splitlines()]
    assert [(r["image_key"], r["id"], r["status"]) for r in rows] == [("1", "d1", "kept"), ("1", "d2", "kept")]
    assert rows[1]["guess"] == {"guess": "no", "sure": True} and probs[0]["object_ids"] == ["dog2"]
    assert (run / "questions.jsonl").read_text() == ""
    man = json.loads((run / "run_manifest.json").read_text())
    d = man["direct"]
    assert d["images"] == {"called": 1, "failed": 0, "skipped": 1} and d["yes_no_kept"] == {"yes": 1, "no": 0}
    assert d["questions"]["by_kind_steps_status"] == {"object": {"one_step": {"kept": 1}}, "yes_no": {"one_step": {"kept": 1}}}
    assert d["single_forms_kept"] == 1 and d["data_problems"]["images_with_kind"] == {"mask": 1}
    assert d["cost_by_step"]["direct"]["calls"] == 1 and d["cost_by_step"]["guess"]["calls"] == 1
    assert set(man["prompts_sha256"]) == {"capqa_direct_system.v19", "capqa_direct_user.v1", "capqa_yes_no_guess_system.v1"}
    assert man["models"]["live_calls"] == 2 and len([r for r in sc.requests if r["n_images"]]) == 1
    ledger = [json.loads(x) for x in (tmp_path / "data/model_ledger.jsonl").read_text().splitlines()]
    assert len(ledger) == 2 and all(r["tag"] == "run:dtest" for r in ledger)
    first = (run / "direct_questions.jsonl").read_bytes()

    n = len(sc.requests)
    assert capqa_run.main(["c.yaml", "--cache-only"]) == 0 and len(sc.requests) == n        # no provider call
    assert (run / "direct_questions.jsonl").read_bytes() == first
    man = json.loads((run / "run_manifest.json").read_text())
    assert man["models"]["live_calls"] == 0 and man["models"]["cached_calls"] == 2
    assert len((tmp_path / "data/model_ledger.jsonl").read_text().splitlines()) == 2       # cached calls write no row


def test_cache_only_stops_on_a_miss(tmp_path, monkeypatch):
    _project(tmp_path)
    sc = Scripted({"questions": [D_OBJ]})
    monkeypatch.setitem(PROVIDERS, "scripted", sc)
    monkeypatch.chdir(tmp_path)
    assert capqa_run.main(["c.yaml", "--cache-only"]) == 1 and sc.requests == []
    man = json.loads((tmp_path / "data/runs/dtest/run_manifest.json").read_text())
    assert "cache only" in man["stopped"]


def test_not_runnable_without_a_key(tmp_path, monkeypatch):
    _project(tmp_path)
    cfg = yaml.safe_load((tmp_path / "c.yaml").read_text())
    cfg["reviewer"] = {"provider": "openai", "model": "m"}
    cfg["guesser"] = {"provider": "openai", "model": "m"}
    cfg["models"] = {"allow_paid_api": True}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    assert capqa_run.main(["c.yaml"]) == 2
    assert not (tmp_path / "data/runs/dtest/traces").exists()
