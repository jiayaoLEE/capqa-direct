"""``python -m capqa.run`` in a scratch project root: the run files, the manifest, the dry run and a cache-only replay."""
import copy
import json

import pytest
import yaml

from capqa import run as capqa_run
from capqa.gateway import PROVIDERS
from conftest import Scripted, make_scene
from test_pipeline import D_OBJ, D_YES, DIRECT_CFG


def _project(tmp_path, extra=()):
    """Scenes t:1 (five listed objects) and t:2 (one listed object: no call), then a copy of t:1 per id in ``extra``."""
    scene = make_scene(tmp_path)
    one = copy.deepcopy(scene)
    one["scene_id"], one["image"]["image_id"] = "t:2", "2"
    one["texts"][0]["spans"] = [s for s in one["texts"][0]["spans"] if s["object_ids"] == ["boy"]]
    one["objects"] = [o for o in one["objects"] if o["object_id"] == "boy"]
    more = []
    for k in extra:
        c = copy.deepcopy(scene)
        c["scene_id"], c["image"]["image_id"] = f"t:{k}", str(k)
        more.append(c)
    (tmp_path / "configs/bench").mkdir(parents=True)
    (tmp_path / "configs/bench/b.yaml").write_text("dataset: ds\n")
    sp = tmp_path / "data/scenes/b/dev/scenes.jsonl"
    sp.parent.mkdir(parents=True)
    sp.write_text("".join(json.dumps(s) + "\n" for s in (scene, one, *more)))
    role = {"provider": "scripted", "model": "m"}
    cfg = {"run_id": "dtest", "bench_set": "b", "set": "dev", **DIRECT_CFG, "reviewer": role, "models": {}}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))


def test_run_writes_its_files_and_counts(tmp_path, monkeypatch):
    """The run files, the manifest's direct block; an image with one listed object gets no call; the dry run calls no
    model; a cache-only replay gives the same files without calling the provider."""
    _project(tmp_path)
    sc = Scripted({"data_problems": [{"kind": "mask", "ids": [5], "quote": "", "why": "x"}], "questions": [D_OBJ, D_YES]})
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
    assert "guess" not in rows[1] and probs[0]["object_ids"] == ["dog2"]
    assert (run / "questions.jsonl").read_text() == ""
    man = json.loads((run / "run_manifest.json").read_text())
    d = man["direct"]
    assert d["images"] == {"called": 1, "failed": 0, "skipped": 1} and d["yes_no_kept"] == {"yes": 1, "no": 0}
    assert d["questions"]["by_kind_steps_status"] == {"object": {"one_step": {"kept": 1}}, "yes_no": {"one_step": {"kept": 1}}}
    assert d["single_forms_kept"] == 1 and d["data_problems"]["images_with_kind"] == {"mask": 1}
    assert list(d["cost_by_step"]) == ["direct"] and d["cost_by_step"]["direct"]["calls"] == 1
    assert set(man["prompts_sha256"]) == {"capqa_direct_system.v19", "capqa_direct_user.v1"} and "yes_no_guess" not in man
    assert man["models"]["live_calls"] == 1 and len([r for r in sc.requests if r["n_images"]]) == 1
    ledger = [json.loads(x) for x in (tmp_path / "data/model_ledger.jsonl").read_text().splitlines()]
    assert len(ledger) == 1 and all(r["tag"] == "run:dtest" for r in ledger)
    first = (run / "direct_questions.jsonl").read_bytes()

    n = len(sc.requests)
    assert capqa_run.main(["c.yaml", "--cache-only"]) == 0 and len(sc.requests) == n        # no provider call
    assert (run / "direct_questions.jsonl").read_bytes() == first
    man = json.loads((run / "run_manifest.json").read_text())
    assert man["models"]["live_calls"] == 0 and man["models"]["cached_calls"] == 1
    assert len((tmp_path / "data/model_ledger.jsonl").read_text().splitlines()) == 1       # cached calls write no row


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
    cfg["models"] = {"allow_paid_api": True}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    assert capqa_run.main(["c.yaml"]) == 2
    assert not (tmp_path / "data/runs/dtest/traces").exists()


def _set_cfg(tmp_path, **kv):
    cfg = yaml.safe_load((tmp_path / "c.yaml").read_text())
    cfg.update(kv)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))


def _rows(tmp_path, name="direct_questions.jsonl"):
    return [json.loads(x) for x in (tmp_path / "data/runs/dtest" / name).read_text().splitlines()]


def _manifest(tmp_path):
    return json.loads((tmp_path / "data/runs/dtest/run_manifest.json").read_text())


def test_failed_image_and_resume(tmp_path, monkeypatch):
    """An image whose call raises writes no trace and no row and is listed under ``failed``; the other images are
    written. The same config run again calls only the failed image (the others come from the cache), and a third run
    makes no call at all."""
    _project(tmp_path, extra=[3])
    sc = Scripted({"questions": [D_OBJ, D_YES]}, fail_if="image_key: 3")
    monkeypatch.setitem(PROVIDERS, "scripted", sc)
    monkeypatch.chdir(tmp_path)
    run = tmp_path / "data/runs/dtest"
    assert capqa_run.main(["c.yaml"]) == 1
    man = _manifest(tmp_path)
    assert man["failed"] == [{"scene_id": "t:3", "error": "ProviderError: scripted: HTTP 500 for 'image_key: 3'"}]
    assert man["n_images"] == 3 and man["n_images_done"] == 2 and man["stopped"] is None
    assert man["direct"]["images"] == {"called": 1, "failed": 0, "skipped": 1}   # images.failed counts invalid JSON only
    assert sorted(p.name for p in (run / "traces").iterdir()) == ["1.json", "2.json"]
    assert [(r["image_key"], r["id"]) for r in _rows(tmp_path)] == [("1", "d1"), ("1", "d2")]
    assert {json.loads(x)["scene_id"] for x in (run / "calls.jsonl").read_text().splitlines()} == {"t:1"}
    assert len((tmp_path / "data/model_ledger.jsonl").read_text().splitlines()) == 1          # a failed call: no row
    assert len(sc.requests) == 2

    sc.fail_if = None                                                          # the provider is back
    assert capqa_run.main(["c.yaml"]) == 0
    assert [r["prompt"].splitlines()[0] for r in sc.requests[2:]] == ["image_key: 3"]          # only the failed image
    man = _manifest(tmp_path)
    assert man["failed"] == [] and man["models"]["live_calls"] == 1 and man["models"]["cached_calls"] == 1
    assert man["direct"]["images"] == {"called": 2, "failed": 0, "skipped": 1}
    assert [(r["image_key"], r["id"]) for r in _rows(tmp_path)] == [("1", "d1"), ("1", "d2"), ("3", "d1"), ("3", "d2")]
    first = (run / "direct_questions.jsonl").read_bytes()

    assert capqa_run.main(["c.yaml"]) == 0 and len(sc.requests) == 3           # resume: nothing new to ask
    man = _manifest(tmp_path)
    assert man["models"]["live_calls"] == 0 and man["models"]["cached_calls"] == 2
    assert man["direct"]["cost_by_step"]["direct"] == {"calls": 2, "live_calls": 0, "cost": 0.0, "live_cost": 0.0}
    assert (run / "direct_questions.jsonl").read_bytes() == first
    assert len((tmp_path / "data/model_ledger.jsonl").read_text().splitlines()) == 2


def test_limit_image_keys_and_min_things(tmp_path, monkeypatch):
    _project(tmp_path, extra=[3])
    sc = Scripted({"questions": [D_YES]})
    monkeypatch.setitem(PROVIDERS, "scripted", sc)
    monkeypatch.chdir(tmp_path)
    assert capqa_run.main(["c.yaml", "--limit", "1"]) == 0
    man = _manifest(tmp_path)
    assert man["n_images"] == 1 and man["direct"]["images"] == {"called": 1, "failed": 0, "skipped": 0} and len(sc.requests) == 1
    assert [r["image_key"] for r in _rows(tmp_path)] == ["1"]

    _set_cfg(tmp_path, image_keys=[3, "2"])                                   # numbers or strings, in the set's order
    assert capqa_run.main(["c.yaml"]) == 0
    man = _manifest(tmp_path)
    assert man["n_images"] == 2 and man["direct"]["images"] == {"called": 1, "failed": 0, "skipped": 1}
    assert [r["prompt"].splitlines()[0] for r in sc.requests[1:]] == ["image_key: 3"]
    assert [r["image_key"] for r in _rows(tmp_path)] == ["3"]

    _set_cfg(tmp_path, image_keys=["2", "9"])
    with pytest.raises(SystemExit, match=r"image_keys not in the set .*\['9'\]"):
        capqa_run.main(["c.yaml"])
    _set_cfg(tmp_path, image_keys=["3"], scene_limit=2)                         # image 3 is beyond scene_limit
    with pytest.raises(SystemExit, match="beyond scene_limit"):
        capqa_run.main(["c.yaml"])

    _set_cfg(tmp_path, image_keys=None, scene_limit=None, direct_min_things=6)    # 5 listed objects < 6: no call
    n = len(sc.requests)
    assert capqa_run.main(["c.yaml"]) == 0 and len(sc.requests) == n
    man = _manifest(tmp_path)
    assert man["direct"]["images"] == {"called": 0, "failed": 0, "skipped": 3} and man["direct"]["min_things"] == 6
    t = json.loads((tmp_path / "data/runs/dtest/traces/1.json").read_text())
    assert t["direct_skipped"] == "few_objects" and "direct_call" not in t and _rows(tmp_path) == []


def test_run_budget_stops_and_keeps_what_is_done(tmp_path, monkeypatch):
    """models.max_calls reached: the run stops (exit 1, manifest ``stopped``), the images done before are written."""
    _project(tmp_path, extra=[3])
    _set_cfg(tmp_path, models={"max_calls": 1})
    sc = Scripted({"questions": [D_YES]})
    monkeypatch.setitem(PROVIDERS, "scripted", sc)
    monkeypatch.chdir(tmp_path)
    assert capqa_run.main(["c.yaml"]) == 1 and len(sc.requests) == 1
    man = _manifest(tmp_path)
    assert "model call budget exhausted (1 live calls)" in man["stopped"] and man["failed"] == []
    assert man["n_images_done"] == 2 and [r["image_key"] for r in _rows(tmp_path)] == ["1"]
