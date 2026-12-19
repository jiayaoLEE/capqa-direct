"""Direct mode, one image: the one call, the program checks of questions and data problems.
A scripted provider stands in for the model; no network, no real data."""
import json
import re

import pytest

from capqa import tags
from capqa.calls import Role, RunContext, load_prompt
from capqa.gateway import PROVIDERS, ModelGateway
from capqa.pipeline import (ScenePipeline, direct_problems, direct_question, direct_questions, parse_tagged, repair_tags,
                            reported_objects)
from capqa.run import direct_rows, direct_summary, problem_rows
from conftest import CAPTION, Scripted

DIRECT_CFG = {"direct": True, "question_tags": True, "direct_system_prompt": "capqa_direct_system.v19",
              "direct_user_prompt": "capqa_direct_user.v1"}
D_OBJ = {"kind": "object", "steps": [{"from": [1], "relation": "walking on", "to": [2]}], "question": "What is <the boy:1> walking on?",
         "answer": {"phrase": "the road", "ids": [2]}, "wrong_options": ["<the tree:3>", "<the first dog:4>"],
         "relation": ["spatial"], "confidence": "high"}
D_MULTI = {"kind": "multi", "steps": [{"from": [1], "relation": "followed by", "to": [4, 5]}],
           "question": "Which of these follow <the boy:1>?", "correct_options": ["<the first dog:4>", "<the second dog:5>"],
           "wrong_options": ["<the tree:3>"], "relation": ["spatial"], "confidence": "medium"}
D_YES = {"kind": "yes_no", "steps": [{"from": [1], "relation": "walking on", "to": [2]}],
         "question": "Is <the boy:1> walking on <the road:2>?", "answer": "Yes", "relation": ["spatial"], "confidence": "high"}


def _direct_run(tmp_path, monkeypatch, scene, out, cache="d", seq=None, **extra):
    sc = Scripted(out, seq=seq)
    monkeypatch.setitem(PROVIDERS, "scripted", sc)
    ctx = RunContext(run_id="t", seed=1, params={}, models=ModelGateway(tmp_path / f"{cache}.sqlite", {}), root=tmp_path)
    role = {"provider": "scripted", "model": "m"}
    cfg = {**DIRECT_CFG, **extra}
    return sc, ScenePipeline(cfg, Role("reviewer", role)).run(ctx, tmp_path, "ds", scene)


def _objects(scene):
    return tags.build(scene)["objects"]


def test_direct_one_call_end_to_end(scene, tmp_path, monkeypatch):
    problems = [{"kind": "mask", "ids": [5], "quote": "", "why": "5 marks the road too"},
                {"kind": "caption_wrong", "ids": [3, 1], "quote": "a big green tree besides him", "why": "the tree is far"},
                {"kind": "Caption_Unconfirmed", "ids": [1], "quote": "the boy smiles", "why": "too small"},
                {"kind": "noise", "ids": [9], "quote": "", "why": ""}]
    yes_reported = {**D_YES, "question": "Is <the second dog:5> behind <the boy:1>?", "answer": "no",
                    "steps": [{"from": [5], "relation": "behind", "to": [1]}]}
    multi = {**D_MULTI, "correct_options": ["<the first dog:4>"], "wrong_options": ["<the tree:3>", "<the road:2>"],
             "steps": [{"from": [1], "relation": "followed by", "to": [4]}]}
    out = {"data_problems": problems, "questions": [D_OBJ, multi, D_YES, yes_reported, {**D_OBJ, "question": "what is <the boy:1> walking on"}]}
    sc, t = _direct_run(tmp_path, monkeypatch, scene, out)
    image_calls = [r for r in sc.requests if r["n_images"]]
    assert len(image_calls) == 1 and image_calls[0]["n_images"] == 2                    # original + marked, one call
    assert len(sc.requests) == 1                                                          # no other call
    req = image_calls[0]
    assert req["system"] == load_prompt("capqa_direct_system.v19").strip()
    assert "image_key: 1" in req["prompt"] and "1: A boy" in req["prompt"] and "{{" not in req["prompt"]
    assert "<A boy:1> is walking on <the road:2>" in req["prompt"]
    assert req["content"][0].get("cache_breakpoint") and req["content"][-1].get("cache_breakpoint")
    assert t["write"] == {"skipped": "direct"} and t["questions"] == [] and t["direct"] is True
    dc = t["direct_call"]
    assert dc["system_prompt"] == "capqa_direct_system.v19" and dc["user_prompt"] == "capqa_direct_user.v1"
    assert dc["error"] is None and dc["parsed"] == out and len(dc["calls"]) == 1 and dc["user"] == req["prompt"]
    assert dc["images"][0] == "Image 1: The original image."
    qs = t["direct_questions"]
    assert [(q["id"], q["kind"], q["status"]) for q in qs] == [
        ("d1", "object", "kept"), ("d2", "multi", "kept"), ("d3", "yes_no", "kept"), ("d4", "yes_no", "dropped"),
        ("d5", "object", "duplicate")]
    assert qs[0]["forms"] == ["open", "single"] and qs[0]["n_steps"] == 1 and qs[0]["question"] == "What is the boy walking on?"
    assert qs[0]["answer"] == {"phrase": "the road", "ids": [2], "object_ids": ["road"]}
    assert [o["object_ids"] for o in qs[0]["wrong_options"]] == [["tree"], ["dog1"]] and qs[0]["flags"] == []
    assert qs[1]["forms"] == ["multi"] and [o["ids"] for o in qs[1]["correct_options"]] == [[4]]
    assert qs[2]["answer"] == "yes"
    assert qs[3]["reasons"] == ["USES_REPORTED_OBJECT"] and qs[4]["reasons"] == ["DUPLICATE_OF:d1"]
    dp = t["data_problems"]
    assert [p["kind"] for p in dp] == ["mask", "caption_wrong", "caption_unconfirmed", "noise"]
    assert dp[0]["flags"] == [] and dp[0]["object_ids"] == ["dog2"] and dp[0]["names"] == ["Two dogs"]
    assert dp[1]["flags"] == []                                              # the quote is in the caption (tags removed)
    assert dp[2]["flags"] == ["QUOTE_NOT_IN_CAPTION"]
    assert dp[3]["flags"] == ["KIND_INVALID", "UNKNOWN_NUMBER", "WHY_MISSING"] and not dp[3]["valid"]
    rows = direct_rows(t)
    assert [r["id"] for r in rows] == ["d1", "d2", "d3", "d4", "d5"] and rows[0]["scene_id"] == "t:1" and rows[0]["image_key"] == "1"
    assert rows[0]["spans"][0]["object_ids"] == ["boy"] and rows[0]["tagged_question"] == D_OBJ["question"]
    assert "proposed" not in rows[0] and rows[3]["proposed"] == yes_reported
    prow = problem_rows(t)
    assert len(prow) == 4 and prow[0]["kind"] == "mask" and prow[0]["ids"] == [5] and prow[1]["quote"] == problems[1]["quote"]
    s = direct_summary([t], rows, prow)
    assert s["images"] == {"called": 1, "failed": 0, "skipped": 0}
    assert s["questions"]["by_kind_steps_status"]["yes_no"] == {"one_step": {"kept": 1, "dropped": 1}}
    assert s["single_forms_kept"] == 1 and s["yes_no_kept"] == {"yes": 1, "no": 0}
    assert s["data_problems"]["by_kind"]["mask"] == 1 and s["data_problems"]["images_with_kind"]["caption_wrong"] == 1
    assert list(s["cost_by_step"]) == ["direct"] and s["cost_by_step"]["direct"]["calls"] == 1


def test_direct_question_checks(scene):
    objs = _objects(scene)
    chk = lambda e, reported=(): direct_question(e, objs, CAPTION, set(reported))
    r = chk(D_OBJ)
    assert r["status"] == "kept" and r["reasons"] == [] and r["object_count"] == 1
    assert chk({**D_OBJ, "kind": "open"})["reasons"] == ["KIND_INVALID"]
    assert chk("text")["reasons"] == ["STRUCTURE"]
    assert chk({**D_OBJ, "question": "What is <the boy:1 walking on?"})["reasons"] == ["TAG_MALFORMED"]
    assert chk({**D_OBJ, "question": "What is <the boy:8> walking on?"})["reasons"] == ["UNKNOWN_NUMBER"]
    assert chk({**D_OBJ, "steps": []})["reasons"] == ["STEPS_INVALID"]
    assert chk({**D_OBJ, "steps": [{"from": [1], "relation": "on", "to": [9]}]})["reasons"] == ["STEPS_INVALID"]
    assert chk({**D_OBJ, "steps": ["x"]})["steps_error"] == "step 1 is not an object"
    two = [{"from": [1], "relation": "walking on", "to": [2]}, {"from": [3], "relation": "near", "to": [2]}]
    r = chk({**D_OBJ, "steps": two})
    assert r["reasons"] == ["STEPS_NOT_CONNECTED"] and r["n_steps"] == 2
    chain = [{"from": [3], "relation": "beside", "to": [1]}, {"from": [1], "relation": "walking on", "to": [2]}]
    r = chk({**D_OBJ, "question": "What is <the one:1> beside <the tree:3> walking on?", "steps": chain})
    assert r["status"] == "kept" and r["n_steps"] == 2
    r = chk({**D_OBJ, "relation": ["nearby"], "confidence": "sure"})
    assert r["status"] == "kept" and {"RELATION_LABEL_INVALID", "CONFIDENCE_INVALID"} <= set(r["flags"])
    assert r["relation"] is None and r["confidence"] is None
    assert chk({**D_OBJ, "confidence": " High "})["confidence"] == "high"
    r = chk({**D_OBJ, "question": "What is <the boy:1> walking on next to <the road:2>?"})
    assert r["reasons"] == ["ANSWER_NAMED_IN_QUESTION"]
    assert chk({**D_OBJ, "answer": {"phrase": "x", "ids": [9]}})["reasons"] == ["UNKNOWN_NUMBER"]
    assert chk({**D_OBJ, "answer": None})["reasons"] == ["ANSWER_INVALID"]
    assert "STEPS_MISS_ANSWER" in chk({**D_OBJ, "answer": {"phrase": "the tree", "ids": [3]}, "wrong_options": []})["flags"]
    # wrong options: the answer, the same object twice, not one tag, named in the question, reported
    r = chk({**D_OBJ, "wrong_options": ["<the road:2>", "<the tree:3>", "<a tree:3>", "the dog", "<the boy:1>", "<a dog:4> here",
                                        "<the second dog:5>"]}, reported=[5])
    assert r["status"] == "kept" and [o["ids"] for o in r["wrong_options"]] == [[3]] and r["forms"] == ["open"]
    assert [f for f in r["flags"] if f.startswith(("WRONG_OPTION", "NO_SINGLE"))] == [
        "WRONG_OPTION_IS_ANSWER", "WRONG_OPTION_REPEATED", "WRONG_OPTION_TAG_MALFORMED", "WRONG_OPTION_NAMED_IN_QUESTION",
        "WRONG_OPTION_NOT_ONE_TAG", "WRONG_OPTION_REPORTED_OBJECT", "NO_SINGLE_FORM:1"]
    assert chk({**D_OBJ, "wrong_options": ["<a:3>", "<b:4>", "<c:5>"]})["forms"] == ["open", "single"]
    # words after the tag (direct_option_words_after_tag): one tag at the start plus words is one option
    r = direct_question({**D_OBJ, "wrong_options": ["<a dog:4> here", "<the tree:3> on the left", "here <a:5>",
                                                    "<a:5> beside <b:4>", "<c:5> near <d:99>"]}, objs, CAPTION, set(), True)
    assert [o["text"] for o in r["wrong_options"]] == ["<a dog:4> here", "<the tree:3> on the left", "<a:5> beside <b:4>"]
    assert [o["phrase"] for o in r["wrong_options"]] == ["a dog", "the tree", "a"]
    assert [o["ids"] for o in r["wrong_options"]] == [[4], [3], [5]]     # a later tag only has to be a known number
    assert [f for f in r["flags"] if f.startswith("WRONG_OPTION")] == ["WRONG_OPTION_NOT_ONE_TAG", "WRONG_OPTION_UNKNOWN_NUMBER"]
    m = direct_question({**D_MULTI, "correct_options": [o + " there" for o in D_MULTI["correct_options"]]},
                        objs, CAPTION, set(), True)
    assert m["status"] == "kept"
    assert direct_question({**D_MULTI, "correct_options": [o + " there" for o in D_MULTI["correct_options"]]},
                           objs, CAPTION, set())["status"] == "dropped"
    assert "NO_SINGLE_FORM:0" in chk({k: v for k, v in D_OBJ.items() if k != "wrong_options"})["flags"]
    # multi
    assert chk(D_MULTI)["status"] == "kept"
    assert chk({**D_MULTI, "wrong_options": []})["reasons"] == ["MULTI_OPTIONS_COUNT:2", "MULTI_NO_WRONG_OPTION"]
    assert chk({**D_MULTI, "correct_options": [], "wrong_options": ["<a:2>", "<b:3>", "<c:4>"]})["reasons"] == ["MULTI_NO_CORRECT_OPTION"]
    assert chk({**D_MULTI, "wrong_options": ["<the dogs:4>"]})["reasons"] == ["MULTI_OPTION_REPEATED"]
    assert chk({**D_MULTI, "wrong_options": ["the tree"]})["reasons"] == ["MULTI_OPTION_TAG_MALFORMED"]
    assert chk({**D_MULTI, "wrong_options": ["<the boy:1>"]})["reasons"] == ["MULTI_OPTION_NAMED_IN_QUESTION"]
    assert chk({**D_MULTI, "wrong_options": None})["reasons"] == ["MULTI_OPTIONS_NOT_LISTS"]
    assert chk(D_MULTI, reported=[5])["reasons"] == ["USES_REPORTED_OBJECT"]
    # yes / no
    assert chk(D_YES)["answer"] == "yes"
    assert chk({**D_YES, "answer": "maybe"})["reasons"] == ["ANSWER_INVALID"]
    assert "NOT_A_YES_NO_QUESTION" in chk({**D_YES, "question": "What is <the boy:1> on <the road:2>?"})["flags"]
    assert chk(D_YES, reported=[2])["reasons"] == ["USES_REPORTED_OBJECT"]
    # a nested tag is flattened (repair_tags) and flagged
    r = chk({**D_OBJ, "question": "What is <the one beside <the tree:3>:1> walking on?", "steps": chain})
    assert r["status"] == "kept" and "TAG_REPAIRED" in r["flags"] and r["question_as_written"].startswith("What is <the one beside")
    assert r["tagged_question"] == "What is <the one:1> beside <the tree:3> walking on?"
    # duplicates: the same kind and text (case, final "?") -> the later one; another kind is not a duplicate
    qs = direct_questions([D_YES, {**D_YES, "question": "is <the boy:1> walking on <the road:2>", "answer": "no"},
                           {**D_YES, "kind": "object", "answer": {"phrase": "the tree", "ids": [3]}}], objs, CAPTION, set())
    assert [(q["id"], q["status"]) for q in qs] == [("d1", "kept"), ("d2", "duplicate"), ("d3", "kept")]
    assert direct_questions(None, objs, CAPTION, set()) == []


def test_direct_problems_checks(scene):
    objs = _objects(scene)
    got = direct_problems([{"kind": "unclear_object", "ids": [4], "quote": "", "why": "dark"},
                           {"kind": "caption_wrong", "ids": ["3"], "quote": "<A BOY:1> is walking on  the road", "why": "x"},
                           {"kind": "caption_wrong", "ids": [3], "quote": "", "why": "x"},
                           {"kind": "mask", "ids": "two", "why": "x"}, {"kind": "mask", "ids": [], "why": "x"}, 7], objs, CAPTION)
    assert [p["flags"] for p in got] == [[], [], ["QUOTE_NOT_IN_CAPTION"], ["IDS_INVALID"], ["NO_IDS"], ["STRUCTURE"]]
    assert got[1]["ids"] == [3] and got[3]["ids"] == "two" and [p["valid"] for p in got] == [True, True, True, False, False, False]
    assert reported_objects(got) == {4}
    assert direct_problems(None, objs, CAPTION) == []


def test_direct_problems_kinds_and_subs(scene, tmp_path, monkeypatch):
    """Kinds mask / caption / unclear_object with a sub; only mask area (or a mask without a valid sub) and
    unclear_object keep their objects out of the questions; entries without a sub key are read as before."""
    objs = _objects(scene)
    got = direct_problems([{"kind": "mask", "sub": " Area ", "ids": [4], "quote": "", "why": "x"},
                           {"kind": "mask", "sub": "link", "ids": [3], "quote": "", "why": "x"},
                           {"kind": "caption", "sub": "wrong", "ids": [3, 1], "quote": "a big green tree besides him", "why": "x"},
                           {"kind": "caption", "sub": "unconfirmed", "ids": [1], "quote": "the boy smiles", "why": "x"},
                           {"kind": "unclear_object", "sub": "", "ids": [5], "quote": "", "why": "x"},
                           {"kind": "mask", "sub": "linked", "ids": [2], "quote": "", "why": "x"},
                           {"kind": "caption", "ids": [1], "quote": "A boy is walking on the road", "why": "x"},
                           {"kind": "caption_wrong", "sub": "wrong", "ids": [1], "quote": "A boy is walking", "why": "x"},
                           {"kind": "unclear_object", "sub": None, "ids": [5], "why": "x"}], objs, CAPTION)
    assert [p["sub"] for p in got] == ["area", "link", "wrong", "unconfirmed", "", "linked", None, "wrong", None]
    assert [p["flags"] for p in got] == [[], [], [], ["QUOTE_NOT_IN_CAPTION"], [], ["SUB_INVALID"], ["SUB_INVALID"],
                                         ["SUB_INVALID"], []]
    assert all(p["valid"] for p in got)                                   # SUB_INVALID stays valid for counting
    assert reported_objects(got) == {4, 5, 2}                             # area, unclear, invalid mask sub; not link (3)
    old = direct_problems([{"kind": "mask", "ids": [3], "quote": "", "why": "x"},
                           {"kind": "caption_unconfirmed", "ids": [1], "quote": "A boy is walking", "why": "x"}], objs, CAPTION)
    assert [p["sub"] for p in old] == [None, None] and [p["flags"] for p in old] == [[], []] and reported_objects(old) == {3}
    # in the pipeline: a question on the mask/link object is kept, one on the mask/area object dropped
    out = {"data_problems": [{"kind": "mask", "sub": "link", "ids": [3], "quote": "", "why": "x"},
                             {"kind": "mask", "sub": "area", "ids": [5], "quote": "", "why": "x"},
                             {"kind": "unclear_object", "sub": "", "ids": [4], "quote": "", "why": "x"}],
           "questions": [{**D_OBJ, "wrong_options": []},
                         {**D_YES, "question": "Is <the tree:3> beside <the boy:1>?", "steps": [{"from": [3], "relation": "beside", "to": [1]}]},
                         {**D_YES, "question": "Is <the second dog:5> behind <the boy:1>?", "steps": [{"from": [5], "relation": "behind", "to": [1]}]}]}
    _, t = _direct_run(tmp_path, monkeypatch, scene, out, cache="problems")
    assert [(q["status"], q["reasons"]) for q in t["direct_questions"]] == [
        ("kept", []), ("kept", []), ("dropped", ["USES_REPORTED_OBJECT"])]
    prow = problem_rows(t)
    assert [r["sub"] for r in prow] == ["link", "area", ""]
    s = direct_summary([t], direct_rows(t), prow)["data_problems"]
    assert s["by_kind"] == {"mask": 2, "unclear_object": 1}
    assert s["by_kind_sub"] == {"mask/link": 1, "mask/area": 1, "unclear_object": 1}
    assert s["images_with_kind_sub"] == {"mask/area": 1, "mask/link": 1, "unclear_object": 1}
    assert s["objects_excluded"] == 2 and s["objects_mask_link"] == 1


def test_direct_skip_parse_error_and_settings(scene, tmp_path, monkeypatch):
    sc, t = _direct_run(tmp_path, monkeypatch, scene, {"data_problems": [], "questions": []}, cache="few", direct_min_things=6)
    assert sc.requests == [] and t["direct_skipped"] == "few_objects" and "direct_call" not in t and t["direct_questions"] == []
    sc, t = _direct_run(tmp_path, monkeypatch, scene, "not json", cache="bad")
    assert len(sc.requests) == 2 and t["direct_call"]["error"] and t["direct_call"]["parsed"] is None   # asked once more
    assert t["direct_questions"] == [] and t["data_problems"] == []
    assert "Your previous output was invalid" in sc.requests[1]["prompt"]
    sc, t = _direct_run(tmp_path, monkeypatch, scene, {"questions": []}, cache="nodp")    # data_problems missing: valid
    assert t["direct_call"]["error"] is None and len(sc.requests) == 1 and t["data_problems"] == []
    sc, t = _direct_run(tmp_path, monkeypatch, scene, {"data_problems": []}, cache="noq")    # questions missing: invalid
    assert t["direct_call"]["error"] and len(sc.requests) == 2
    sc, t = _direct_run(tmp_path, monkeypatch, scene, {"data_problems": [], "questions": [D_YES]}, cache="all",
                        review_all_masks=True, marks_layout="spread")
    assert t["review_all_masks"] and "\n6: unnamed" in t["direct_call"]["user"]
    assert t["direct_questions"][0]["status"] == "kept"
    role = Role("r", {"provider": "scripted", "model": "m"})
    p = ScenePipeline(DIRECT_CFG, role)
    assert p.direct_min_things == 2
    for bad in ({"question_tags": False}, {"direct_system_prompt": None}, {"direct_user_prompt": None},
                {"direct": False}, {"direct_min_things": -1}, {"marks_layout": "x"}):
        with pytest.raises(ValueError):
            ScenePipeline({**DIRECT_CFG, **bad}, role)
    for removed in ({"yes_no_guess": True}, {"guesser": {"provider": "scripted", "model": "m"}}):     # removed settings
        with pytest.raises(ValueError, match="removed settings"):
            ScenePipeline({**DIRECT_CFG, **removed}, role)


def test_direct_description_and_correction(scene, tmp_path, monkeypatch):
    """A response of {"questions"} only (data_problems read as [], nothing excluded); each question keeps description
    (trimmed, lower-cased) and correction; an invalid description or a corrected one without a correction is flagged,
    never dropped; responses without description get None and no flag."""
    objs = _objects(scene)
    chk = lambda e: direct_question(e, objs, CAPTION, set())
    old = chk(D_OBJ)
    assert old["description"] is None and old["correction"] is None and old["flags"] == [] and old["status"] == "kept"
    r = chk({**D_OBJ, "description": " Kept "})
    assert r["description"] == "kept" and r["correction"] is None and r["flags"] == [] and r["status"] == "kept"
    r = chk({**D_YES, "description": "corrected", "correction": "The caption says near; Image 1 shows on."})
    assert r["description"] == "corrected" and r["correction"].startswith("The caption says") and r["status"] == "kept"
    assert not {"DESCRIPTION_INVALID", "CORRECTION_MISSING"} & set(r["flags"])
    for e, flag in (({**D_OBJ, "description": "fixed"}, "DESCRIPTION_INVALID"),
                    ({**D_OBJ, "description": None}, "DESCRIPTION_INVALID"),
                    ({**D_OBJ, "description": 3}, "DESCRIPTION_INVALID"),
                    ({**D_OBJ, "description": "corrected"}, "CORRECTION_MISSING"),
                    ({**D_OBJ, "description": "corrected", "correction": "  "}, "CORRECTION_MISSING"),
                    ({**D_OBJ, "description": "corrected", "correction": ["x"]}, "CORRECTION_MISSING")):
        r = chk(e)
        assert r["status"] == "kept" and r["reasons"] == [] and flag in r["flags"], (e, r["flags"])
    out = {"questions": [{**D_OBJ, "description": "kept"},
                         {**D_YES, "question": "Is <the second dog:5> behind <the boy:1>?", "answer": "no",
                          "steps": [{"from": [5], "relation": "behind", "to": [1]}],
                          "description": "corrected", "correction": "The caption says beside; Image 1 shows behind."}]}
    sc, t = _direct_run(tmp_path, monkeypatch, scene, out, cache="desc")
    assert t["direct_call"]["error"] is None and len([r for r in sc.requests if r["n_images"]]) == 1
    assert t["data_problems"] == []
    qs = t["direct_questions"]
    assert [(q["status"], q["description"]) for q in qs] == [("kept", "kept"), ("kept", "corrected")]
    assert qs[1]["correction"] == "The caption says beside; Image 1 shows behind."


def test_direct_prompts_load_and_fill(scene, tmp_path, version="capqa_direct_system.v19"):
    system, user_t = load_prompt(version), load_prompt("capqa_direct_user.v1")
    assert "{{" not in system and set(re.findall(r"\{\{([A-Z_]+)\}\}", user_t)) == {"IMAGE_KEY", "OBJECT_LIST", "TAGGED_CAPTION"}
    role = Role("r", {"provider": "scripted", "model": "m"})
    p = ScenePipeline({**DIRECT_CFG, "direct_system_prompt": version}, role)
    inp = p.inputs(tmp_path, "ds", scene)
    s, user, blocks = p.direct_request(inp)
    assert s == system.strip() and "{{" not in user and "}}" not in user
    assert user.startswith("image_key: 1\n") and tags.object_list_text(inp["objects"]) in user and inp["tagged_caption"] in user
    assert [b["type"] for b in blocks].count("image") == 1 + len(inp["marks"]["files"])


def test_all_masks_inputs(scene, tmp_path):
    role = Role("r", {"provider": "scripted", "model": "m"})
    inp = ScenePipeline({**DIRECT_CFG, "review_all_masks": True}, role).inputs(tmp_path, "ds", scene)
    assert len(inp["objects"]) == 6 and inp["marks"]["files"][0]["path"].split("/")[-2].endswith("__all")


def test_reviewer_prompt_cache_key_per_image():
    """A reviewer prompt_cache_key with {image_key} becomes one key per image; without it the role is unchanged."""
    p = ScenePipeline(DIRECT_CFG, Role("reviewer", {"provider": "openai", "model": "m", "prompt_cache_key": "capqa-{image_key}"}))
    r = p.reviewer_for("000000147049")
    assert r.params()["prompt_cache_key"] == "capqa-000000147049" and p.reviewer.cfg["prompt_cache_key"] == "capqa-{image_key}"
    plain = ScenePipeline(DIRECT_CFG, Role("reviewer", {"provider": "openai", "model": "m", "prompt_cache_key": "fixed"}))
    assert plain.reviewer_for("1") is plain.reviewer and plain.reviewer.params()["prompt_cache_key"] == "fixed"


def test_parse_tagged():
    p = parse_tagged("What is <the man:3> holding next to <two dogs:4, 5>?")
    assert p["error"] is None and p["question"] == "What is the man holding next to two dogs?"
    assert [(s["phrase"], s["ids"]) for s in p["spans"]] == [("the man", [3]), ("two dogs", [4, 5])]
    assert all(p["question"][s["start"]:s["end"]] == s["phrase"] for s in p["spans"])
    assert parse_tagged("What is < the man :3> holding?")["question"] == "What is the man holding?"
    for bad in ("What is <the man:3 holding?", "What is the man:3> holding?", "What is <a man holding <a cup:2>:1>?",
                "What is <:3> holding?", "What is the man holding?", "What is <the man:x> holding?", "", None):
        assert parse_tagged(bad)["error"], bad


def test_repair_tags():
    steps = [{"from": [21], "relation": "immediately to the left of", "to": [22]},
             {"from": [22], "relation": "immediately to the left of", "to": [17]}]
    nested = "Who is beside <the one immediately to the left of <the one immediately to the left of <the red cup:21>:22>:17>?"
    assert repair_tags(nested, [14], steps) == ("Who is beside <the one:17> immediately to the left of <the one:22> "
                                                "immediately to the left of <the red cup:21>?")
    # without a matching step relation every own word stays in the tag; the clean text is the same
    assert repair_tags("What is near <the one left of <the cup:21>:22>?", [3]) == "What is near <the one left of:22> <the cup:21>?"
    last = lambda rel: [{"from": [1], "relation": "x", "to": [2]}, {"from": [2], "relation": rel, "to": [24]}]
    assert repair_tags("Who is <the one:24> right of <the one:23> near <the table:22>?", [24], last(" Right  of")) == \
        "Who is right of <the one:23> near <the table:22>?"
    assert repair_tags("Which person is <the other one:31> standing on <the thing:1>?", ["31"], last("standing on")) == \
        "Which person is standing on <the thing:1>?"
    # not repaired when the words after the tag do not start with the last step's relation (a clause)
    for text in ("What is <the thing:24> whose right end is behind <the one:23>?",
                 "What is <the one:24> that <the one:4> is standing on?"):
        assert repair_tags(text, [24], last("has its right end behind")) == text
        assert repair_tags(text, [24]) == text                     # no steps: no repair (b)
    # not repaired: no nested tag, the answer not first, not right after the opening words, other numbers, unclosed
    for text, ans in [("Who is right of <the one:23>?", [24]), ("Who is right of <the one:23> near <the man:24>?", [24]),
                      ("What does <the man:24> hold?", [24]), ("Who is <the one:24, 25> right of <the one:23>?", [24]),
                      ("Who stands right of <the one:24>?", [24]), ("Who is near <the one left of <the cup:21>?", [3])]:
        assert repair_tags(text, ans) == text


def test_direct_question_checks_more(scene):
    """The reason codes and flags test_direct_question_checks does not reach."""
    objs = _objects(scene)
    chk = lambda e, reported=(), wa=False: direct_question(e, objs, CAPTION, set(reported), wa)
    many = [{"id": i, "object_id": f"o{i}"} for i in range(1, 9)]          # a synthetic object list of 8
    # steps: from / to that are not numbers
    r = chk({**D_OBJ, "steps": [{"from": "boy", "relation": "on", "to": [2]}]})
    assert r["reasons"] == ["STEPS_INVALID"] and r["steps_error"].startswith("step 1: from / to 'boy'")
    assert chk({**D_OBJ, "steps": [{"from": [True], "relation": "on", "to": [2]}]})["reasons"] == ["STEPS_INVALID"]
    # object: the answer or a tagged object reported -> dropped
    assert chk(D_OBJ, reported=[2])["reasons"] == ["USES_REPORTED_OBJECT"]
    assert chk(D_OBJ, reported=[1])["reasons"] == ["USES_REPORTED_OBJECT"]
    # object: wrong options not a list / not text; more than MAX_SINGLE_WRONG valid ones
    r = chk({**D_OBJ, "wrong_options": "<the tree:3>"})
    assert r["status"] == "kept" and r["flags"] == ["WRONG_OPTIONS_NOT_A_LIST", "NO_SINGLE_FORM:0"] and r["forms"] == ["open"]
    r = chk({**D_OBJ, "wrong_options": [3, "<the tree:3>", "<a dog:4>"]})
    assert r["flags"] == ["WRONG_OPTION_NOT_TEXT"] and r["forms"] == ["open", "single"]
    five = direct_question({**D_OBJ, "wrong_options": [f"<x:{i}>" for i in range(3, 8)]}, many, CAPTION, set())
    assert five["status"] == "kept" and five["forms"] == ["open"] and five["flags"] == ["NO_SINGLE_FORM:5"]
    # object: flags program_check passes through (the question is kept)
    r = chk({**D_OBJ, "question": "Where is <the boy:1> walking?"})
    assert r["status"] == "kept" and r["flags"] == ["NOT_WHAT_WHO_WHICH"]
    r = chk({**D_OBJ, "question": "What is <the boy:1> walking on near object 4?"})
    assert r["status"] == "kept" and r["flags"] == ["NUMBER_IN_QUESTION"]
    r = chk({**D_OBJ, "question": "What are <two dogs:4, 5> following?", "answer": {"phrase": "the boy", "ids": [1]},
             "wrong_options": ["<the tree:3>", "<the road:2>"], "steps": [{"from": [4, 5], "relation": "following", "to": [1]}]})
    assert r["status"] == "kept" and r["flags"] == ["GROUP_IN_QUESTION"] and r["object_count"] == 2
    r = chk({**D_OBJ, "question": "What follows <the boy:1>?", "answer": {"phrase": "two dogs", "ids": [4, 5]},
             "wrong_options": ["<the tree:3>", "<the road:2>"], "steps": [{"from": [1], "relation": "followed by", "to": [5, 4]}]})
    assert r["status"] == "kept" and r["flags"] == ["GROUP_ANSWER"] and r["answer"]["object_ids"] == ["dog1", "dog2"]
    # steps against tags: the first step does not start from a tagged object; an intermediate object is not tagged
    r = chk({**D_OBJ, "steps": [{"from": [2], "relation": "under", "to": [1]}, {"from": [1], "relation": "walking on", "to": [2]}]})
    assert r["status"] == "kept" and r["flags"] == ["STEP_START_NOT_TAGGED"]
    r = chk({**D_OBJ, "steps": [{"from": [1], "relation": "near", "to": [3]}, {"from": [3], "relation": "beside", "to": [2]}]})
    assert r["status"] == "kept" and r["flags"] == ["STEP_OBJECT_NOT_TAGGED"] and r["n_steps"] == 2
    # multi: options that are not text, not one tag, unknown; too many; the last step misses a correct option
    assert chk({**D_MULTI, "wrong_options": [7]})["reasons"] == ["MULTI_OPTION_NOT_TEXT"]
    assert chk({**D_MULTI, "wrong_options": ["<the tree:3> on the left"]})["reasons"] == ["MULTI_OPTION_NOT_ONE_TAG"]
    assert chk({**D_MULTI, "wrong_options": ["<the cat:9>"]})["reasons"] == ["MULTI_OPTION_UNKNOWN_NUMBER"]
    r = chk({**D_MULTI, "wrong_options": ["<the tree:3> on the left"]}, wa=True)          # words after the tag allowed
    assert r["status"] == "kept" and r["wrong_options"][0]["ids"] == [3]
    six = direct_question({**D_MULTI, "wrong_options": [f"<x:{i}>" for i in (2, 3, 6, 7)]}, many, CAPTION, set())
    assert six["reasons"] == ["MULTI_OPTIONS_COUNT:6"]
    r = chk({**D_MULTI, "steps": [{"from": [1], "relation": "followed by", "to": [4]}]})
    assert r["status"] == "kept" and r["flags"] == ["STEPS_MISS_ANSWER"]
    # yes / no: no final "?"; a number written in the text
    r = chk({**D_YES, "question": "Is <the boy:1> walking on <the road:2>."})
    assert r["status"] == "kept" and r["flags"] == ["NOT_A_YES_NO_QUESTION"]
    r = chk({**D_YES, "question": "Is <the boy:1> walking on <the road:2> near #4?"})
    assert r["status"] == "kept" and r["flags"] == ["NUMBER_IN_QUESTION"]
    r = chk({**D_MULTI, "question": "Which of these follow <the boy:1> past mask 2?"})
    assert r["status"] == "kept" and r["flags"] == ["NUMBER_IN_QUESTION"]


def test_program_check_flags_the_direct_path_cannot_reach():
    """program_check flags that direct_question never emits: it passes confidence 1.0 (no CONFIDENCE_RANGE), takes the
    objects from the tags of the same text (no PHRASE_NOT_IN_QUESTION) and drops QUOTE_NOT_IN_CAPTION."""
    from capqa.pipeline import program_check

    q = {"direction": "forward", "question": "What is the boy walking on?", "confidence": 1.5,
         "objects": [{"phrase": "a tall man", "ids": [1]}], "answer": {"phrase": "the road", "ids": [2]}}
    codes = [f["code"] for f in program_check(q, "the boy walks", CAPTION, {1, 2})["flags"]]
    assert codes == ["QUOTE_NOT_IN_CAPTION", "PHRASE_NOT_IN_QUESTION", "CONFIDENCE_RANGE"]
    ok = {**q, "confidence": 0.5, "objects": [{"phrase": "A boy", "ids": [1]}]}
    assert program_check(ok, "A boy is walking on the road", CAPTION, {1, 2})["flags"] == []


def test_duplicate_rule(scene):
    """Only kept questions count: a dropped one never makes a later one a duplicate, and a duplicate points at the
    first kept one. The key is kind + clean text (spaces, case, final "?" ignored)."""
    objs = _objects(scene)
    bad = {**D_YES, "answer": "maybe"}
    qs = direct_questions([bad, D_YES, {**D_YES, "question": "IS  <the boy:1>   walking on <the road:2> ?"},
                           {**D_YES, "question": "is <the boy:1> walking on <the road:2>"}], objs, CAPTION, set())
    assert [(q["status"], q["reasons"]) for q in qs] == [("dropped", ["ANSWER_INVALID"]), ("kept", []),
                                                         ("duplicate", ["DUPLICATE_OF:d2"]), ("duplicate", ["DUPLICATE_OF:d2"])]
    assert qs[2]["flags"] == [] and qs[2]["answer"] == "yes"                 # the record itself stays complete
    # the clean text decides, not the numbers: two questions that read the same are duplicates even when their
    # tags point at different objects (as documented in direct_questions)
    a = {**D_YES, "question": "Is <the dog:4> behind <the boy:1>?", "steps": [{"from": [4], "relation": "behind", "to": [1]}]}
    b = {**D_YES, "question": "Is <the dog:5> behind <the boy:1>?", "steps": [{"from": [5], "relation": "behind", "to": [1]}]}
    assert [q["status"] for q in direct_questions([a, b], objs, CAPTION, set())] == ["kept", "duplicate"]


def test_reask_after_invalid_json(scene, tmp_path, monkeypatch):
    """Not JSON, then valid JSON: the second answer is used and both calls are in the trace; a rerun answers both
    from the cache. Both invalid: the trace keeps the error (the last reason and the start of the last output), the
    raw second answer and both calls; no question, and the image counts as failed in the summary."""
    sc, t = _direct_run(tmp_path, monkeypatch, scene, None, cache="r1", seq=["Sorry, here it is: {oops", {"questions": [D_YES]}])
    dc = t["direct_call"]
    assert len(sc.requests) == 2 and "Your previous output was invalid (not JSON:" in sc.requests[1]["prompt"]
    assert sc.requests[1]["prompt"].startswith(sc.requests[0]["prompt"])
    assert dc["error"] is None and dc["parsed"] == {"questions": [D_YES]} and dc["raw"] == json.dumps({"questions": [D_YES]})
    assert [(c["attempt"], c["cached"], c["step"], c["role"]) for c in dc["calls"]] == [(1, False, "direct", "reviewer"),
                                                                                       (2, False, "direct", "reviewer")]
    assert [q["status"] for q in t["direct_questions"]] == ["kept"]
    assert [r["attempt"] for r in t["call_log"]] == [1, 2] and t["call_log"][0]["raw_response"] == "Sorry, here it is: {oops"
    sc2, again = _direct_run(tmp_path, monkeypatch, scene, "never sent", cache="r1")      # same cache: no new call
    assert sc2.requests == [] and [c["cached"] for c in again["direct_call"]["calls"]] == [True, True]
    assert again["direct_questions"] == t["direct_questions"]

    sc, t = _direct_run(tmp_path, monkeypatch, scene, None, cache="r2", seq=["not json", {"data_problems": []}])
    dc = t["direct_call"]
    assert len(sc.requests) == 2 and dc["parsed"] is None
    assert dc["error"] == "$.questions: missing; last output: {\"data_problems\": []}"
    assert dc["raw"] == "{\"data_problems\": []}" and [c["attempt"] for c in dc["calls"]] == [1, 2]
    assert t["direct_questions"] == [] and t["data_problems"] == []
    assert direct_summary([t], [], [])["images"] == {"called": 1, "failed": 1, "skipped": 0}
