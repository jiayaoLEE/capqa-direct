# Design notes

How the engine is built, why the prompt and the program checks look the way they do, what the reference run
produced, and what is still open. `README.md` covers installing and running.

## 1. Goal

A grounded QA dataset: every question is about a relation between objects in an image, and every object a question,
an answer or an option mentions is linked to a region (mask) of the image.

The source is ConCor-1 `coconut_pancap`: COCO images with panoptic masks and a long caption in which object mentions
are tagged with the numbers of their masks. The engine turns one such image into questions.

## 2. How the engine works

One image costs one vision-model call. That is a fixed constraint (cost), and the design follows from it.

```
scene (image, masks, tagged caption)
   │  program: draw the marked images, build the object list
   ▼
one call to gpt-6.2-sol  ──►  JSON: questions (kind, steps, tags, answer, options, confidence, kept / corrected)
   │  program: check tags, steps and options; keep, flag or drop each question
   ▼
one text-only call to gpt-6-luna per kept yes/no question (no image): can it be guessed?  ──►  status "guessable"
   ▼
direct_questions.jsonl  ──►  scripts/build_demo_site.py  ──►  static demo site
```

### What the model receives

The full prompt is in [PROMPT.md](PROMPT.md).

| Input | What it is |
|---|---|
| Image 1 | the original image; the only evidence of what is true |
| Marked images | Image 1 with every listed region outlined and numbered |
| Object list | each number with its dataset name; includes masks the caption never mentions |
| Caption | the tagged description; it suggests relations to ask about and may be wrong |

### What the model writes

| Kind | Asks | Answer |
|---|---|---|
| `object` | which object or group is in a relation | one listed object or a group, plus 2–4 wrong options, so the question can also be shown as single choice |
| `multi` | which of the offered objects are in a relation | all offered objects that fit |
| `yes_no` | whether a relation holds between two objects | yes or no, in roughly equal numbers |

Every question also carries:

- `steps`: a chain of object → relation → object. A multi-step question names only its starting object and writes
  each intermediate object as `<the one:N>`, followed by the relation that identifies it.
- `confidence`: high, medium or low, the model's own judgement.
- `description`: `kept`, or `corrected` with a `correction` sentence when the question states what the image shows
  against a caption or object-list description that the image clearly contradicts.

### What the program does

The model is never trusted on form. For every question the program:

- parses every `<words:number>` tag and checks that each number is a listed object;
- checks that the steps are valid and connect into one chain;
- checks the options: each is one listed object, wrong options are not the answer, an option does not repeat an
  object already named in the question;
- marks a question with the same kind and text as an earlier kept one as a duplicate;
- records `status` (kept, dropped, duplicate or guessable), the `reasons` and `flags` for things worth a look.

Dropped questions stay in `direct_questions.jsonl` with their reasons and the model's original entry.

A kept yes/no question then goes, as text only, to a small model that answers it without the image. A question it
answers correctly and with certainty is marked `guessable` and is not counted as kept.

An image with fewer than two listed objects gets no call.

## 3. Why the prompt is written this way

The prompt is short on purpose (about 1,500 words, of which about 1,000 are rules). Its structure is fixed: Task →
Input → the steps in one list → the rules of each step, numbered, one thing per rule → Output → one example.

| Part of the prompt | What it is for |
|---|---|
| "Image 1 is the only evidence of what is true" | the caption and the object list contain mistakes; the model must not copy them into questions |
| Rule 1: "Ask about actions and belonging first, and about position last" | without an order of relations nearly every question is about position |
| Rule 3: corrections | a wrong caption description is fixed inside the question and labelled, in the same call, instead of in a separate checking step |
| Rule 5: "Write every kind of question with one step, with two steps, and with three or more" | asking only to *prefer* deeper questions does not produce them; demanding each depth for each kind does |
| Rule 6 and the tag table | tags follow the text-span standard in [TEXT_SPAN_ANNOTATION_GUIDELINES.md](TEXT_SPAN_ANNOTATION_GUIDELINES.md): head noun and premodifiers inside the tag, everything after the noun outside (`<the dog:1> on the left`) |
| Rule 10: left, right, in front, behind | for a person, an animal or a vehicle the object's own side differs from the viewer's; the question must say which is meant |
| Step 2: "as a strict examiner looking for a reason to reject it" | the model removes its own weak questions before the program sees them |
| Confidence in one paragraph, by the model's own judgement | detailed criteria per level are not needed; the model uses high and medium |
| One complete worked example at the end | it fixes the output format. Without a complete example the model puts tags inside answers and writes steps that do not connect |

Two conventions for editing the prompt:

- Do not add a sentence for a case an existing rule already decides. Rules are general criteria, not lists of cases.
- The example inside the prompt must itself pass the program checks: every record of the example should come out
  `kept` when parsed. An example that breaks a rule teaches the model to break it.

## 4. The reference run

`configs/direct_v19.yaml` on the 54 images of `concor_coconut_pancap_v92`; output in `examples/`, shown on the demo
site. The counts come from the program and describe what was written, not whether each question is correct.

| | |
|---|---:|
| Images called / failed | 54 / 0 |
| Questions written | 966 |
| Kept / dropped by the program / guessable without the image | 912 / 43 / 11 |
| Kept, by kind: object / multi / yes_no | 336 / 160 / 416 |
| Kept object questions that also have a single-choice form | 299 |
| Kept yes_no, by answer: yes / no | 206 / 210 |
| Kept, by steps: one / two / three or more | 547 / 199 / 166 |
| Kept, by confidence: high / medium / low | 803 / 109 / 0 |
| Kept, by description: kept / corrected | 632 / 280 |
| Kept questions per image: median (min–max) | 17 (2–27) |
| Cost at list prices | 2.76 USD (image calls 2.74, yes/no guesses 0.02) |

Of the 43 dropped questions, 38 are `multi` questions with an option that is already named in the question
(`MULTI_OPTION_NAMED_IN_QUESTION`), 4 have the answer named in the question, 1 has no wrong option.

## 5. Known limitations

1. **Multi-step questions that need only one step.** When the intermediate object is the only one of its kind in the
   image, replacing `<the one:N>` by its name gives a one-step question. No rule prevents this. Requiring that every
   `the one` have other objects of its kind in the image does prevent it, but then almost no multi-step questions are
   written.
2. **References that are not unique.** "The dark arched doorway" when the wall has several, "the small window", one
   car in a row of similar cars, one sheep in a flock. The prompt says a reference must fit exactly one object, but
   the model does not always check the whole image.
3. **Left / right / in front / behind and facing.** A side effect of rule 10 is that some names end in "from the
   viewer's perspective". Whether "in front of" judged from the camera is acceptable for a vehicle facing away is
   not settled.
4. **Multi questions whose options repeat an object of the chain.** The program drops them (38 in the reference
   run), and the prompt does not state the rule, so fewer multi-step `multi` questions survive than could.
5. **Source data.** Some masks consist of two separate pieces and the number is drawn on the smaller one; some
   captions state a wrong direction or relation; some masks are not mentioned in the caption and appear only by their
   dataset class name. Caption mistakes are handled by `corrected`. A wrong mask cannot be reported with the current
   prompt; the program does accept an optional `data_problems` list in the response if a prompt asks for one.
6. **No human-labelled evaluation.** There is no set of questions judged by annotators yet, so there is no measured
   share of wrong questions per kind or per confidence level.
7. **Scale.** The engine has been run on samples of 54 to 99 images of `coconut_pancap`, not on a full split.

## 6. Future work

1. Label a sample by hand (for example 200 questions over the kinds and depths), so that prompt changes can be
   compared on correctness and not only on counts.
2. Settle the convention for facing and state it in one sentence of rule 10.
3. State in the `multi` row of the kinds table that an option may not be an object already named in the question,
   and compare the number of dropped questions.
4. Try one sentence against limitation 1, for example requiring that the relation after `the one` be needed to tell
   the intermediate object from another object of its kind.
5. Run on a larger sample, then on a full split; read the cost from the run manifest of the smaller run first.

## 7. Working conventions

- Change one thing per run, on the same images, and name the run by what changed.
- Prompt files are versioned by file name and never edited in place; a change is a new file and a new config.
- Every model call goes through the gateway: cached, written to the ledger, and not started once a spending limit
  is reached. Raise a limit on purpose; do not remove it.
- Run `--dry-run` first: it builds every request and makes no call.
