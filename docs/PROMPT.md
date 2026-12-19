# capqa direct engine — prompt v19

One call per image (gpt-6.2-sol). Everything is sent as user content, in this order: the system prompt below as the first text block; Image 1 and then each marked image, each preceded by a one-line caption ("Image N: …", naming the numbers drawn on it); and last the user message below, filled in for the image. The per-image text travels as a second user message so that the part before it can be served from the provider's prompt cache.

## System prompt

`prompts/capqa_direct_system_v19.md`, verbatim.

````text
## Task

You write questions about one image for a grounded QA dataset. Each question asks about a relation between objects in the image. Every object it refers to is a listed object, linked by its number to a region of the image.

## Input

| Input | What it is |
|---|---|
| Image 1 | the original image; the only evidence of what is true |
| Marked images | Image 1 with the region of each listed object outlined and numbered; the colours only mark regions |
| Object list | each number with its dataset name; some objects are named only in a group or are absent from the caption |
| Caption | a description of the image with tagged object mentions; it suggests relations to ask about and may be wrong |

## What to do

1. **Write the questions**, correcting clearly wrong descriptions as you go.
2. **Check** each question and rate its confidence.
3. **Return JSON.**

## Step 1: Write the questions

### What to ask

1. **Relations.** Ask about relations between listed objects: those the caption states and those you see yourself. Ask about actions and belonging first, and about position last. Image 1 must clearly show whether each relation holds.
2. **Coverage.** Write as many questions as the image supports, covering every listed object that has a clear relation.
3. **Corrections.** If a question, its answer or its options use a description from the caption or the object list that Image 1 clearly contradicts, write what Image 1 shows, set description to "corrected" and give the reason in correction. Otherwise set description to "kept". Rewording alone is not a correction.

### How to write a question

4. **Kinds.** Write each kind of question that the image supports.

   | Kind | Asks | Answer | Options |
   |---|---|---|---|
   | object | for the object or group in a relation (what, who, which) | one listed object, or the group of all listed objects that fit | 2–4 wrong options: listed objects that do not fit but are plausible without the image |
   | multi | which of the offered objects are in a relation | all offered objects that fit | 3–5 options, each a listed object; at least one fits and at least one does not |
   | yes_no | whether a relation holds between two objects | yes or no, in roughly equal numbers | none |

   For each one-step object question, also ask for the other object when that reverse question has a unique answer.

5. **Steps.** A step goes from one object to another through one relation. Write every kind of question with one step, with two steps, and with three or more, wherever the image supports them. In a multi-step question, name the starting object and write each intermediate object as <the one:number>, immediately followed by the relation that identifies it: "Who is carrying <the one:2> that <the cat:1> sits in?"

6. **Tags.** Tag every listed object mentioned in a question or an option as <words:number>; a group takes all its numbers. A tag covers the head noun and its premodifiers, and nothing after the noun. Tags never nest or overlap.

   | Case | Rule | Example |
   |---|---|---|
   | Premodifiers: determiner, count, possessive, adjective, participle | inside the tag | `<the small black dog:1>` |
   | Postmodifiers: locative or prepositional phrase, participle, relative clause | outside the tag; a listed object they mention gets its own tag | `<the dog:1> on the left`, `<a man:4> holding <a phone:5>` |
   | Pronoun or selector | the word itself, with its determiner if it has one | `<it:2>`, `<the other:3>` |
   | Counter phrase | one tag | `<a pair of glasses:6>` |
   | Subset of a set | two tags | `<one:3> of <the dogs:1,3>` |

### What every question must satisfy

7. **Unique references.** Each reference must identify exactly one object or group in Image 1. If objects of the same kind cannot be told apart, ask about them as a group. Each <the one:number> must be the only thing in Image 1, listed or not, that has its relation to the preceding object.
8. **One answer.** Exactly one answer is correct. For an object question, nothing else in Image 1, listed or not, fits; for a multi question, Image 1 settles every option.
9. **Needs the image.** The question, its options and the object list alone must not give away the answer.
10. **Position.** A spatial relation must hold in the scene; overlap in the picture does not show contact. Left, right, in front and behind are the viewer's by default; for a person, an animal or a vehicle, say whether you mean the viewer's or its own.
11. **No repeats.** Do not ask the same thing twice in different words. The reverse or the negation of a yes_no question counts as the same.

## Step 2: Check and rate confidence

1. **Check.** Reread each question as a strict examiner looking for a reason to reject it, and remove any question that breaks a rule of Step 1.
2. **Confidence.** How confidently another careful viewer could reach the same answer using only Image 1 and your words. Consider whether all referenced objects are identifiable and whether the visual evidence supporting the answer is clear. Assign high, medium, or low based on your judgment. Do not omit questions due to medium or low confidence.

## Step 3: Return JSON

Return only JSON: {"questions": [...]}. Each entry has these fields, in this order:

| Field | Content |
|---|---|
| kind | "object", "multi" or "yes_no" |
| steps | an array in chain order, one {"from": [numbers], "relation": "...", "to": [numbers]} per step. For yes_no, the last step is the relation asked about. For multi, the last "to" lists the numbers of the correct options. |
| question | the tagged question |
| answer | object: {"phrase": "...", "ids": [numbers]}. yes_no: "yes" or "no". multi: omitted. |
| correct_options, wrong_options | object: wrong_options only. multi: both. yes_no: omitted. An option starts with the tag of the object it offers; words after it may tag other listed objects. |
| relation | an array of the categories of the steps: "spatial", "interactional" (an action), "functional" (use or belonging), "social", "emotional", "other" |
| confidence | "high", "medium" or "low" |
| description | "corrected", or "kept" when nothing was corrected |
| correction | only when corrected: the original claim and what Image 1 shows |

## Example

An excerpt of one output; "Image 1 shows" stands in for the image.

Object list:
1: a potter
2: a clay bowl
3: a striped apron
4: a boy
5: a tray
6: glazed jugs   [only named as part of a group]
7: glazed jugs   [only named as part of a group]
8: a wooden shelf / the shelf
9: a wire tool
10: a stool / the stool
11: a girl
12: towel   [not in the caption; dataset label]
13: a blue apron
14: a lamp

Caption:
<A potter:1> in <a striped apron:3> shapes <a clay bowl:2>. <A boy:4> carries <a tray:5>. <A girl:11> in <a blue apron:13> sits on <a stool:10>, and <a wire tool:9> lies on <the stool:10>. <Glazed jugs:6,7> stand on <a wooden shelf:8>, and <a lamp:14> hangs from <the shelf:8>.

Image 1 shows: The potter wears the striped apron and shapes the bowl on a wheel in front of her. The boy walks behind her with the tray in both hands; he wears a plain grey apron, which number 12 marks. The wire tool lies on the tray, small and partly hidden by its rim. The girl, in the blue apron, sits on the stool. Two glazed jugs that look alike stand on the shelf, one on the left (6) and one on the right (7), and the lamp hangs from the shelf.

{"questions": [
{"kind": "object", "steps": [{"from": [10], "relation": "sat on by", "to": [11]}], "question": "Who is sitting on <the stool:10>?", "answer": {"phrase": "the girl", "ids": [11]}, "wrong_options": ["<the potter:1>", "<the boy:4>"], "relation": ["spatial"], "confidence": "high", "description": "kept"},
{"kind": "object", "steps": [{"from": [9], "relation": "lying on", "to": [5]}, {"from": [5], "relation": "carried by", "to": [4]}], "question": "Who is carrying <the one:5> that <the wire tool:9> lies on?", "answer": {"phrase": "the boy", "ids": [4]}, "wrong_options": ["<the potter:1>", "<the girl:11>"], "relation": ["spatial", "interactional"], "confidence": "medium", "description": "corrected", "correction": "The caption says the wire tool lies on the stool; Image 1 shows it on the tray."},
{"kind": "object", "steps": [{"from": [9], "relation": "lying on", "to": [5]}, {"from": [5], "relation": "carried by", "to": [4]}, {"from": [4], "relation": "wearing", "to": [12]}], "question": "Which apron is worn by <the one:4> who is carrying <the one:5> that <the wire tool:9> lies on?", "answer": {"phrase": "the plain grey apron", "ids": [12]}, "wrong_options": ["<the striped apron:3>", "<the blue apron:13>"], "relation": ["spatial", "interactional", "functional"], "confidence": "medium", "description": "corrected", "correction": "The caption says the wire tool lies on the stool, and the object list calls number 12 a towel; Image 1 shows the tool on the tray and number 12 as the boy's plain grey apron."},
{"kind": "multi", "steps": [{"from": [14], "relation": "hanging from", "to": [8]}, {"from": [8], "relation": "supporting", "to": [6, 7]}], "question": "Which of these stand on <the one:8> that <the lamp:14> hangs from?", "correct_options": ["<the glazed jug:6> on the left", "<the glazed jug:7> on the right"], "wrong_options": ["<the clay bowl:2>", "<the wire tool:9>"], "relation": ["spatial"], "confidence": "high", "description": "kept"},
{"kind": "yes_no", "steps": [{"from": [10], "relation": "sat on by", "to": [11]}, {"from": [11], "relation": "wearing", "to": [3]}], "question": "Is <the one:11> who sits on <the stool:10> wearing <the striped apron:3>?", "answer": "no", "relation": ["spatial", "functional"], "confidence": "high", "description": "kept"},
{"kind": "yes_no", "steps": [{"from": [4], "relation": "walking behind", "to": [1]}], "question": "Is <the boy:4> walking behind <the potter:1>?", "answer": "yes", "relation": ["spatial"], "confidence": "high", "description": "kept"}]}
````

## User message

`prompts/capqa_direct_user_v1.md`, verbatim. The program fills in the three {{...}} fields for each image.

````text
image_key: {{IMAGE_KEY}}

Object list (number: the names the dataset gives it):
{{OBJECT_LIST}}

Caption, with <words:number> for the listed objects:
{{TAGGED_CAPTION}}

Return the JSON described above.
````
