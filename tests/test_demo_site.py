"""scripts/build_demo_site.py on a tiny synthetic run: the run is written by ``capqa.run`` with the scripted provider in a
scratch project root, and the script's ROOT points there. No network, no model call."""
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from capqa import run as capqa_run
from capqa.gateway import PROVIDERS
from conftest import Scripted
from test_pipeline import D_MULTI, D_OBJ, D_YES
from test_run import _project

pytest.importorskip("scipy")
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_demo_site.py"
CORRECTED = {**D_YES, "question": "Is <the second dog:5> behind <the boy:1>?", "answer": "no",
             "steps": [{"from": [5], "relation": "behind", "to": [1]}], "description": "corrected",
             "correction": "The caption says the dogs follow; Image 1 shows them beside the boy."}
TWO_STEP = {**D_OBJ, "question": "What is <the one:1> beside <the tree:3> walking on?", "description": "kept",
            "steps": [{"from": [3], "relation": "beside", "to": [1]}, {"from": [1], "relation": "walking on", "to": [2]}]}


@pytest.fixture
def site(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("build_demo_site", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    shutil.copytree(SCRIPT.parents[1] / "prompts", tmp_path / "prompts")      # the build's prompt-line check reads them
    _project(tmp_path, extra=[3])
    monkeypatch.chdir(tmp_path)
    return mod


def _run(tmp_path, monkeypatch, out):
    sc = Scripted(out)
    monkeypatch.setitem(PROVIDERS, "scripted", sc)
    assert capqa_run.main(["c.yaml"]) == 0


def test_demo_site_corrections_mode(tmp_path, monkeypatch, site):
    qs = [{**D_OBJ, "description": "kept"}, TWO_STEP, {**D_MULTI, "description": "kept"}, {**D_YES, "description": "kept"},
          CORRECTED, {**D_YES, "answer": "maybe", "description": "kept"}]
    _run(tmp_path, monkeypatch, {"questions": qs})
    out = tmp_path / "site"
    site.build("dtest", out, None)                                             # exits on a failed check
    assert sorted(p.name for p in out.glob("*.html")) == ["browse.html", "corrections.html", "index.html", "stats.html"]
    assert (out / ".direct_demo_site").read_text() == "dtest\n" and site.check(out) == []
    index = json.loads((out / "data/index.json").read_text())
    assert sorted(r["key"] for r in index) == ["1", "3"]                       # image 2 got no call: not on the site
    assert all(r["q"] == 5 and r["p"] == 1 for r in index)                     # kept questions, corrected ones
    rec = json.loads((out / "data/img/1.json").read_text())
    assert rec["counts"] == {"written": 6, "kept": 5, "dropped": 1} and rec["w"] == 80 and rec["h"] == 60
    assert [q["st"] for q in rec["questions"]] == ["kept"] * 5 + ["dropped"] and len(rec["objects"]) == 5
    assert (out / "img/corrections/1_d5.jpg").exists() and (out / "img/1.jpg").exists() and (out / "img/1_t.jpg").exists()
    assert "The caption says the dogs follow" in (out / "corrections.html").read_text()
    assert not (out / "problems.html").exists()

    # the check is real: a prompt line, a missing file and an external resource are each reported
    line = next(ln.strip() for ln in (tmp_path / "prompts/capqa_direct_system_v19.md").read_text().splitlines()
                if len(ln.strip()) > 60 and not ln.lstrip().startswith(("#", "-", "*", "|", "<", "{", "\"")) and "<" not in ln)
    (out / "stats.html").write_text((out / "stats.html").read_text() + f"<p>{line}</p><img src='img/none.jpg'>"
                                    "<script src='https://cdn.example/x.js'></script>")
    problems = site.check(out)
    assert any("stats.html: contains a prompt line" in p for p in problems)
    assert "stats.html: missing img/none.jpg" in problems and "stats.html: external resource https://cdn.example/x.js" in problems
    with pytest.raises(SystemExit, match="was not written by this script"):    # never wipes a folder it did not write
        site.build("dtest", tmp_path / "configs", None)


def test_demo_site_data_problems_mode(tmp_path, monkeypatch, site):
    out_json = {"data_problems": [{"kind": "mask", "sub": "area", "ids": [4], "quote": "", "why": "the mask covers both dogs"},
                                  {"kind": "caption", "sub": "wrong", "ids": [3], "quote": "a big green tree besides him",
                                   "why": "the tree is far"}],
                "questions": [D_OBJ, TWO_STEP, D_YES, {**D_YES, "question": "Is <the first dog:4> near <the boy:1>?",
                                                       "steps": [{"from": [4], "relation": "near", "to": [1]}]}]}
    _run(tmp_path, monkeypatch, out_json)
    out = tmp_path / "site"
    site.build("dtest", out, None)
    assert sorted(p.name for p in out.glob("*.html")) == ["browse.html", "index.html", "problems.html", "stats.html"]
    assert site.check(out) == [] and (out / "assets/problems.js").exists()
    rec = json.loads((out / "data/img/1.json").read_text())
    assert [(p["label"], p["ids"]) for p in rec["problems"]] == [("Mask area is off", [4]), ("Caption is wrong", [3])]
    assert rec["counts"] == {"written": 4, "kept": 3, "dropped": 1}            # the question on the reported dog
    assert sorted(p.name for p in (out / "img/problems").iterdir()) == ["1_p0.jpg", "1_p1.jpg", "3_p0.jpg", "3_p1.jpg"]
