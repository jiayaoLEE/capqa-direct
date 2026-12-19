# capqa direct

A data engine that writes object-grounded questions about an image. For each image, **one vision-model call** reads
the image, its segmentation masks and its tagged caption, and writes questions about relations between objects. Every
object named in a question, an answer or an option is linked to a mask of the image by its number. A program then
checks every question and keeps, flags or drops it.

- Live demo (54 images, 912 kept questions, prompt v19): <https://jyl7777-capqa-demo.static.hf.space/direct/>
- Design notes (why the prompt and the checks look the way they do, known limitations): [docs/DESIGN.md](docs/DESIGN.md).
- The prompt, in full: [docs/PROMPT.md](docs/PROMPT.md).

## How it works

```
scene (image, masks, tagged caption)
   │  program: draw the marked images, build the object list
   ▼
one call to gpt-6.2-sol  ──►  JSON: questions (kind, steps, tags, answer, options, confidence, kept / corrected)
   │  program: check tags, steps and options; keep, flag or drop each question
   ▼
one text-only call to gpt-6-luna per kept yes/no question: can it be answered without the image?
   ▼
direct_questions.jsonl  ──►  scripts/build_demo_site.py  ──►  static demo site
```

The program never trusts the model on form: it parses every tag, checks that every number is a listed object, that
the steps connect and that the options are valid, and records a status and the reasons for every question. Nothing is
dropped silently.

Three kinds of question, each written with one step and with several steps:

| Kind | Example (tags are `<words:mask number>`) | Answer |
|---|---|---|
| `object` | `Who is carrying <the one:2> that <the cat:1> sits in?` | one listed object or a group, plus 2–4 wrong options |
| `multi` | which of the offered objects are in a relation | all offered objects that fit |
| `yes_no` | `Is <the boy:4> walking behind <the potter:1>?` | yes or no |

## Setup

Python 3.9 or newer.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip      # the pip that ships with Python 3.9 cannot install this project
.venv/bin/pip install -e ".[dev,demo]"
.venv/bin/python -m pytest                          # 50 tests, no network, no model call
cp .env.example .env                                # then put the OpenAI key in .env
```

Install in editable mode (`-e`) and run every command from the project root: prompts, configs and `data/` are found
relative to it.

`opencv-python-headless` is held below 5 on purpose: version 5 draws the numbers on the marked images differently, so
its images differ from the ones the reference run was made with.

## Data

Nothing under `data/` is committed. Everything is rebuilt by the commands below.

| Source | What is used | Where it comes from |
|---|---|---|
| ConCor-1 `coconut_pancap` (train) | per image: panoptic masks and a caption whose object mentions are linked to the masks | Hugging Face dataset `UWGZQ/ConCor-1-Data`, revision `7854c217c692d449558c8431e1cbc31c61f386b7`, file `train/coconut_pancap.parquet` (382 MB) |
| COCO panoptic categories | only the `isthing` flag of each category | `annotations/panoptic_train2017.json` inside `panoptic_annotations_trainval2017.zip` on images.cocodataset.org (read by range requests, the archive is not downloaded) |
| COCO train2017 images | the images of the sampled set | `http://images.cocodataset.org/train2017/<id>.jpg`, fetched one by one |

```bash
.venv/bin/python scripts/download_sources.py                 # the two source files into data/raw/, checked by sha256
.venv/bin/python -m capqa.scenes.bench build concor_coconut_pancap_v92    # scenes + images of the 54-image set
```

A **scene** is one image with its objects (merged masks, dataset label, thing / stuff flag) and its caption with
character spans linked to object ids. A **bench set** (`configs/bench/<id>.yaml`) is a frozen list of image ids with
the checksums of the source files it was built from.

The 54 images of `concor_coconut_pancap_v92` are a stratified sample: 3 × 3 cells of number of masks (≤6, 7–12, >12)
by caption length in words (≤45, 46–70, >70), 6 images per cell, taken in a seeded order (seed 20261207). To draw a
new sample, give `scripts/sample_images.py` a new bench id (an existing bench file is never rewritten). The seed is fixed, so a larger `--per-cell` gives a
superset of the 54 images:

```bash
.venv/bin/python scripts/sample_images.py --bench concor_coconut_pancap_v94 --per-cell 10
```

## Running

```bash
.venv/bin/python -m capqa.run configs/direct_v19.yaml --dry-run       # builds every request, calls no model
.venv/bin/python -m capqa.run configs/direct_v19.yaml --limit 3       # 3 images, real calls
.venv/bin/python -m capqa.run configs/direct_v19.yaml                 # all 54 images
```

Always start with `--dry-run`. A run can be stopped and started again: finished calls are answered from the model
cache (`data/model_cache.sqlite`) and cost nothing. `--cache-only` never calls a provider and stops at the first
request that is not cached.

A run writes to `data/runs/<run_id>/`:

| File | Content |
|---|---|
| `direct_questions.jsonl` | one row per question the model wrote, kept or not: kind, steps, question with and without tags, answer, options, confidence, `description` (kept / corrected) with its `correction`, `status` (kept / dropped / duplicate / guessable), `reasons`, `flags` |
| `data_problems.jsonl` | one row per data problem, when the prompt asks the model to report problems of the source data (mask, caption, unclear object); empty with the prompt in this repository |
| `traces/<image>.json` | everything about one image: the request, the parsed response and the first 6,000 characters of the raw one (the whole response is in the model cache), every program check |
| `calls.jsonl` | one row per model call with tokens and cost |
| `run_manifest.json` | config, prompt hashes, counts by kind × steps × status, cost per step |
| `questions.jsonl` | always empty in direct mode |

Two things to know about a run folder:

- An image whose call fails, or whose yes/no guess call fails, writes no rows and is listed under `failed` in the
  manifest. Run the same config again: what was already answered comes from the cache.
- `traces/` is not cleared between runs, and the demo script reads every trace in the folder. Use a new `run_id`
  whenever the set of images changes.

[examples/](examples/) holds `direct_questions.jsonl` and `run_manifest.json` of the reference run, the one the demo
shows (the manifest carries the run id it was recorded under).

### Config

`configs/direct_v19.yaml` runs the system prompt `prompts/capqa_direct_system_v19.md` with gpt-6.2-sol on the 54
images. The settings are commented in the file. The ones you are likely to touch:

| Setting | Meaning |
|---|---|
| `run_id` | folder name under `data/runs/` |
| `bench_set`, `scene_limit`, `image_keys` | which images |
| `direct_system_prompt` | prompt file, written `name.vN` for `prompts/name_vN.md` |
| `direct_option_words_after_tag` | keep it `true` with this prompt: an option may be one tag followed by words (`<the jug:7> on the left`). The default is off, and then such options are dropped |
| `reviewer` | the vision model of the one call (model, effort, `max_tokens`) |
| `guesser` | the text model that tries each yes/no question without the image |
| `workers` | images in parallel |
| `models.max_cost` | limit of live spending for this run, in USD: no new call starts once the recorded spending reaches it |

To change the prompt: copy the prompt file to a new version number, edit the copy, copy the config, change
`run_id`, `direct_system_prompt` and `prompt_cache_key`. Prompt files are never edited in place, so every run stays
reproducible from its config.

### Cost and the spending cap

The reference run (54 images, 966 questions written, 912 kept) cost 2.76 USD at list prices: 2.74 for the 54 image
calls and 0.02 for the 427 yes/no guesses. That is about 0.05 USD per image.

Two limits protect against a runaway run:

- `models.max_cost` in the config: the limit of one run. It is checked before each call against what finished calls
  have cost, so calls already running still finish: a run can end above the limit by up to one call per worker.
- `data/call_cap.json` (optional, shared by all runs): the gateway adds up everything the ledger
  (`data/model_ledger.jsonl`) records under the cap's key, plus the worst case of the calls in flight and of the call
  it is about to make, and refuses the call if the total would pass the cap. Calls in flight are counted per process,
  so two runs started at the same time can together pass the cap. With many workers the reserved worst
  case is large; if a run stops with a cap error although money is left, lower `workers`.

```json
{"key": "my-project-cap", "max_cost": 20,
 "pricing": {"gpt-6.2-sol": {"input_per_mtok": 2.0, "output_per_mtok": 10.0, "currency": "USD"},
             "gpt-6-luna":  {"input_per_mtok": 0.1, "output_per_mtok": 0.5,  "currency": "USD"}}}
```

## Demo site

```bash
.venv/bin/python scripts/build_demo_site.py --run capqa_direct_v19 --out data/demo/capqa_direct_demo_v19
```

The site is static (no server code): a walk-through of one image, statistics of the run, a page of corrected
questions, and a browser of all images and questions. The build checks its own
links and JSON and fails if a line of a system prompt appears in any page: prompts are not published.

The live demo is a static Hugging Face Space. To publish a build, upload the output folder as the Space's `direct/`
folder (`pip install huggingface_hub`, and log in with a write token):

```python
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path="data/demo/capqa_direct_demo_v19", path_in_repo="direct",
                      repo_id="<account>/capqa-demo", repo_type="space", delete_patterns="*")
```

## Layout

| Path | Content |
|---|---|
| `src/capqa/pipeline.py` | the one call per image, the program checks of every question, the yes/no guess |
| `src/capqa/run.py` | command line, parallel run, output files, manifest |
| `src/capqa/tags.py`, `marks.py` | tagged caption and object list; marked images |
| `src/capqa/calls.py` | prompt loading, model roles, JSON calls with one re-ask |
| `src/capqa/gateway/` | model cache, ledger, spending limits, OpenAI provider, fake provider for tests |
| `src/capqa/scenes/` | scene format, `coconut_pancap` scene builder, bench sets |
| `prompts/` | the system prompt, the user message template, the yes/no guess prompt |
| `configs/` | the run config and the bench sets |
| `scripts/` | source download, image sampling, demo site |
| `examples/` | output of the reference run |
| `docs/` | design notes, the prompt in full, the text-span standard that the tags follow |
| `tests/` | 50 tests; none needs the network or a key |

## Reproducibility

Every run records its config and the sha256 of every prompt file in `run_manifest.json`, and a bench set pins the
checksums of the source files it was built from. Model calls are cached by request, so rerunning a finished run reproduces its files exactly and
costs nothing. The model cache is not in the repository: a first run on a new machine makes new calls, and the
model's answers will differ in wording and number from `examples/`.
