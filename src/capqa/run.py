"""Run capqa (direct mode) on the scenes of one bench set.

    python -m capqa.run configs/<run>.yaml [--limit N] [--dry-run] [--cache-only]

``--cache-only`` answers every call from the model cache and never calls a provider (a request that is not cached
stops the run): it replays a finished run without an API key. ``image_keys: [...]`` in the config restricts the run to those images of the set. ``--dry-run`` builds the inputs of
every image (tagged caption, object list, marked images, the request of the one call) and calls no model. Outputs,
under ``data/runs/<run_id>/``:

    run_manifest.json       config, prompt hashes, counts, model usage and cost
    traces/<image>.json     every step's input and output for one image (pipeline.TRACE_SCHEMA)
    questions.jsonl         always empty in direct mode
    direct_questions.jsonl  one row per question of the one call (kept or not): kind, forms, steps, status
    data_problems.jsonl     one row per data problem the call reported (mask, caption, unclear object)
    calls.jsonl             one row per model call
    dry_run_inputs.jsonl    --dry-run only: the inputs of every image

Model calls go through ``capqa.gateway.ModelGateway``: cached in ``data/model_cache.sqlite``, written to
``data/model_ledger.jsonl``, bound by the run's ``models`` budget and by ``data/call_cap.json`` when it exists.

The manifest's ``direct`` block counts the images called / skipped / failed, the questions by kind x one step /
several steps x status, the single-choice forms and the yes / no answers kept, the data problems by kind and by
kind/sub (and the images with each), the listed objects excluded and those reported as mask/link, and the calls and
cost of each step (direct, guess).
"""
from __future__ import annotations

import argparse
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import METHOD_ID, METHOD_VERSION, marks, tags
from .calls import Role, RunContext, prompts_sha256
from .gateway import ModelGateway, NotRunnable
from .paths import Layout
from .pipeline import GUESS_PROMPT, TRACE_SCHEMA, ScenePipeline, excludes
from .scenes import load_scenes
from .util import append_jsonl, load_dotenv, now_iso, read_yaml, write_json, write_jsonl

DIRECT_ROW_KEYS = ("id", "kind", "forms", "n_steps", "steps", "question", "tagged_question", "spans", "object_count", "answer",
                   "correct_options", "wrong_options", "relation", "confidence", "description", "correction", "status", "reasons", "flags")


def direct_rows(trace: dict) -> list:
    """One row per question of the image's call (kept or not). ``guess`` for a guessed yes / no question;
    ``question_as_written``, ``steps_error``, ``tag_error`` when present; ``proposed`` (the model's entry) for a
    question that is not kept."""
    rows = []
    for q in trace.get("direct_questions") or []:
        rows.append({"scene_id": trace["scene_id"], "image_key": trace["image_key"], **{k: q.get(k) for k in DIRECT_ROW_KEYS},
                     **({"guess": q["guess"]} if "guess" in q else {}),
                     **{k: q[k] for k in ("question_as_written", "steps_error", "tag_error") if k in q},
                     **({"proposed": q["proposed"]} if q["status"] not in ("kept", "guessable") else {})})
    return rows


def problem_rows(trace: dict) -> list:
    """One row per data problem the image's call reported."""
    return [{"scene_id": trace["scene_id"], "image_key": trace["image_key"],
             **{k: p.get(k) for k in ("kind", "sub", "ids", "object_ids", "names", "quote", "why", "valid", "flags")},
             **({"proposed": p["proposed"]} if "proposed" in p else {})} for p in trace.get("data_problems") or []]


def _step_calls(calls: list) -> dict:
    return {"calls": len(calls), "live_calls": sum(not c.get("cached") for c in calls),
            "cost": round(sum(c.get("cost") or 0.0 for c in calls), 6),
            "live_cost": round(sum(c.get("cost") or 0.0 for c in calls if not c.get("cached")), 6)}


def direct_summary(done: list, rows: list, problems: list) -> dict:
    """The manifest's counts. Images: called (the call was made), failed (called, no valid JSON), skipped (no call:
    fewer than direct_min_things listed objects). Questions by kind x one_step / several_steps (no_steps when the steps
    are invalid) x status. Cost by step: every gateway call record of the direct calls and the guess calls (cost counts
    cached calls at their price too; live_cost only the calls made now)."""
    called = [t for t in done if "direct_call" in t]
    by = {}
    for r in rows:
        n = r.get("n_steps") or 0
        sk = "no_steps" if n == 0 else "one_step" if n == 1 else "several_steps"
        d = by.setdefault(str(r.get("kind")), {}).setdefault(sk, {})
        d[r["status"]] = d.get(r["status"], 0) + 1
    kinds = sorted({str(p.get("kind")) for p in problems})
    ksub = lambda p: str(p.get("kind")) + (f"/{p['sub']}" if p.get("sub") else "")     # "mask/area"; no sub: the kind
    kinds_sub = sorted({ksub(p) for p in problems})
    ids_of = lambda p: [(p["image_key"], i) for i in p.get("ids") or [] if isinstance(p.get("ids"), list)]
    return {"images": {"called": len(called), "failed": sum(t["direct_call"]["error"] is not None for t in called),
                       "skipped": sum("direct_skipped" in t for t in done)},
            "questions": {"n": len(rows), "status": dict(Counter(r["status"] for r in rows)), "by_kind_steps_status": by},
            "single_forms_kept": sum(r["status"] == "kept" and "single" in (r.get("forms") or []) for r in rows),
            "yes_no_kept": {a: sum(r["kind"] == "yes_no" and r["status"] == "kept" and r.get("answer") == a for r in rows)
                            for a in ("yes", "no")},
            "data_problems": {"n": len(problems), "by_kind": dict(Counter(str(p.get("kind")) for p in problems)),
                              "images_with_kind": {k: len({p["image_key"] for p in problems if str(p.get("kind")) == k})
                                                   for k in kinds},
                              "by_kind_sub": dict(Counter(ksub(p) for p in problems)),
                              "images_with_kind_sub": {k: len({p["image_key"] for p in problems if ksub(p) == k})
                                                       for k in kinds_sub},
                              "objects_excluded": len({x for p in problems if excludes(p) for x in ids_of(p)}),
                              "objects_mask_link": len({x for p in problems if p.get("valid") and p.get("kind") == "mask"
                                                        and p.get("sub") == "link" for x in ids_of(p)})},
            "cost_by_step": {"direct": _step_calls([c for t in called for c in t["direct_call"]["calls"]]),
                             "guess": _step_calls([c for t in called for c in t.get("direct_guess_calls") or []])}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m capqa.run")
    ap.add_argument("config")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images")
    ap.add_argument("--dry-run", action="store_true", help="build the inputs, call no model")
    ap.add_argument("--cache-only", action="store_true",
                    help="answer every call from the model cache, never call a provider (no API key needed); "
                         "a request that is not cached stops the run")
    args = ap.parse_args(argv)
    root = Path.cwd()
    load_dotenv(root)
    cfg = read_yaml(Path(args.config))
    lay = Layout(root)
    bench = read_yaml(lay.bench_config(cfg["bench_set"]))
    dataset, set_name = bench["dataset"], cfg.get("set", "dev")
    if set_name != "dev":
        raise SystemExit("runs use the dev set of a bench set only")
    scenes = list(load_scenes(lay.scenes(cfg["bench_set"], set_name)))
    if not scenes:
        raise SystemExit(f"no scenes at {lay.scenes(cfg['bench_set'], set_name)} (build them: python -m capqa.scenes.bench build {cfg['bench_set']})")
    limit = args.limit or int(cfg.get("scene_limit") or 0)
    scenes = scenes[:limit] if limit else scenes
    if cfg.get("image_keys"):                    # only these images of the set
        want = {str(k) for k in cfg["image_keys"]}
        missing = want - {str(s["image"]["image_id"]) for s in scenes}
        if missing:
            raise SystemExit(f"image_keys not in the set (or beyond scene_limit): {sorted(missing)}")
        scenes = [s for s in scenes if str(s["image"]["image_id"]) in want]
    run_dir = lay.run_dir(cfg["run_id"])
    reviewer = Role("reviewer", cfg["reviewer"])
    pipe = ScenePipeline(cfg, reviewer)

    if args.dry_run:
        rows = []
        for s in scenes:
            inp = pipe.inputs(root, dataset, s)
            system, user, blocks = pipe.direct_request(inp)     # the one call's request, built and not sent
            rows.append({"scene_id": s["scene_id"], "image_key": inp["image_key"], "image_path": str(inp["image_path"]),
                         "tagged_caption": inp["tagged_caption"], "object_list": tags.object_list_text(inp["objects"]),
                         "marks": [f["path"] for f in inp["marks"]["files"]], "layers": inp["marks"]["layers"], "stats": inp["stats"],
                         "direct_call": len(inp["objects"]) >= pipe.direct_min_things, "direct_user": user,
                         "direct_images": [b.get("text") or b.get("path") for b in blocks[1:]],
                         "direct_system_chars": len(system), "direct_user_chars": len(user)})
        out = run_dir / "dry_run_inputs.jsonl"
        write_jsonl(out, rows)
        print(f"dry run: inputs of {len(rows)} images -> {out}; marked images per image: "
              f"{sorted({len(r['marks']) for r in rows})}; no model was called")
        called = [r for r in rows if r["direct_call"]]
        uc = [r["direct_user_chars"] for r in called] or [0]
        print(f"direct: {len(called)} of {len(rows)} images would get a call ({len(rows) - len(called)} with fewer than "
              f"{pipe.direct_min_things} listed objects); system prompt {rows[0]['direct_system_chars'] if rows else 0} chars, "
              f"user text {min(uc)}-{max(uc)} chars (mean {sum(uc) / len(uc):.0f})")
        return 0

    gateway = ModelGateway(lay.model_cache(), cfg["models"], lay.model_ledger(), tag=f"run:{cfg['run_id']}",
                           cache_only=args.cache_only)
    ctx = RunContext(run_id=cfg["run_id"], seed=int(cfg.get("seed", 42)), params=cfg, models=gateway, root=root)
    try:
        gateway.preflight({reviewer.pair(), *([pipe.guesser.pair()] if pipe.guesser else [])})
    except NotRunnable as e:
        print(f"not runnable: {e}", file=sys.stderr)
        return 2
    (run_dir / "traces").mkdir(parents=True, exist_ok=True)
    lock, done, failed = threading.Lock(), [], []

    def one(scene):
        try:
            trace = pipe.run(ctx, root, dataset, scene)
        except NotRunnable:
            raise
        except Exception as e:  # noqa: BLE001  one image must not stop the run; it is reported
            with lock:
                failed.append({"scene_id": scene["scene_id"], "error": f"{type(e).__name__}: {e}"})
            return
        calls = trace.pop("call_log")
        trace["at"] = now_iso()
        n_image_calls = sum(c.get("role") == "reviewer" for c in calls)    # every reviewer-role call carries the images
        if n_image_calls > 1:
            trace["n_image_calls"] = n_image_calls
        write_json(run_dir / "traces" / f"{trace['image_key']}.json", trace)
        with lock:
            done.append(trace)
            append_jsonl(run_dir / "calls.jsonl", [{"scene_id": scene["scene_id"], **c} for c in calls])

    (run_dir / "calls.jsonl").unlink(missing_ok=True)
    stopped = None
    try:
        with ThreadPoolExecutor(max_workers=int(cfg.get("workers") or 1)) as ex:
            list(ex.map(one, scenes))
    except NotRunnable as e:       # a budget or cap stopped the run: keep what is done, say so
        stopped = str(e)
    order = {s["scene_id"]: k for k, s in enumerate(scenes)}
    done.sort(key=lambda t: order[t["scene_id"]])
    write_jsonl(run_dir / "questions.jsonl", [])
    drows = [r for t in done for r in direct_rows(t)]
    prows = [r for t in done for r in problem_rows(t)]
    write_jsonl(run_dir / "direct_questions.jsonl", drows)
    write_jsonl(run_dir / "data_problems.jsonl", prows)
    man = {"run_id": cfg["run_id"], "method": f"{METHOD_ID}.v{METHOD_VERSION}", "at": now_iso(), "config": cfg,
           "bench_set": cfg["bench_set"], "dataset": dataset, "set": set_name, "n_images": len(scenes),
           "n_images_done": len(done), "failed": failed, "stopped": stopped, "n_questions": 0, "status": {},
           "versions": {"trace": TRACE_SCHEMA, "tags": tags.TAGS_VERSION,
                        "marks": marks.SPREAD_VERSION if pipe.marks_layout == "spread" else marks.MARKS_VERSION},
           "marks_layout": pipe.marks_layout, "review_marks": pipe.review_marks, "question_tags": pipe.question_tags,
           "yes_no_guess": pipe.yes_no_guess, "review_all_masks": pipe.review_all_masks,
           "n_images_multi_call": sum(t.get("n_image_calls", 0) > 1 for t in done),
           "images_multi_call": {t["image_key"]: t["n_image_calls"] for t in done if t.get("n_image_calls", 0) > 1},
           "direct": {"system_prompt": pipe.direct_prompts[0], "user_prompt": pipe.direct_prompts[1],
                      "min_things": pipe.direct_min_things, **direct_summary(done, drows, prows)},
           "prompts_sha256": prompts_sha256([*pipe.direct_prompts, *([GUESS_PROMPT] if pipe.yes_no_guess else [])]),
           "models": gateway.stats()}
    write_json(run_dir / "run_manifest.json", man)
    print(f"{cfg['run_id']}: {len(done)}/{len(scenes)} images; live calls {gateway.live_calls}, cached "
          f"{gateway.cached_calls}, cost {gateway.spent:.4f}; direct: images {man['direct']['images']}, questions "
          f"{man['direct']['questions']['status']}, data problems {man['direct']['data_problems']['by_kind']}"
          + (f"; STOPPED: {stopped}" if stopped else "") + (f"; {len(failed)} images failed" if failed else ""))
    return 1 if stopped or failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
