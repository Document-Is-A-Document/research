# Worker q9 — do equal bits per byte mean equal stories? A sample-quality audit

Branch `main-io9rgj-q9`. **IN PROGRESS** (this file is updated after every step; sections marked "pending" have no results yet).
All timings: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware**.

## Setup

`bash experiments/setup_tinystories.sh` (02:20–02:32 UTC, 2026-12-22): 94 existing tests passed; the script printed
**"TinyStories data identical to the reference"**; successor index over the first 200M tokens built in 98 s, peak RSS 8.86 GB,
0.812 GB, successor entries 1,709,313 / 12,331,921 / 36,723,478 (identical to w7's `results/exp06_index_200000000.json`, which I
restored because the setup run rewrote its timing fields). `experiments/06h` (GPT-2-compact token streams) was not needed and not run:
the published models are used through their own tokenizer.

## Rubric for the blind grading (fixed in advance)

Written and committed before any sample of our two models existed and before any graded item was read.

Each item is a prompt (the first sentence(s) of a story) and a continuation of at most 150 tokens. The continuation either ends by
itself (marked `[END OF STORY]`) or was cut at the length limit (marked `[CUT OFF AT LENGTH LIMIT]`). **Being cut off is never
penalised**: a cut continuation is graded on what is there and needs no ending. Paragraph breaks were normalised for all sources
and carry no information. The expected register is a simple story for young children: short sentences and simple vocabulary are
correct style; ordinary story fantasy (talking animals, magic) is fine.

Three integer scores from 1 to 5:

**G — grammar** (is it well-formed English sentence by sentence, regardless of sense)

| | |
|---|---|
| 5 | No errors. Simple or repetitive sentence structure is not an error. |
| 4 | One or two minor slips (agreement, tense, article, a missing or doubled word, an unclosed quotation mark) in otherwise clean text. |
| 3 | Several minor slips, or one or two broken sentences (cannot be parsed, wrong word class, pronoun clash inside a sentence). |
| 2 | Broken sentences are frequent (roughly a third or more), or non-words / garbled characters in several places. |
| 1 | Mostly not grammatical English. |

**C — consistency with the prompt** (does it continue THIS story)

| | |
|---|---|
| 5 | Continues directly from the prompt: same characters (names, gender, kind of creature), setting and situation; what the prompt set up is actually used; nothing contradicts it. |
| 4 | Continues the prompt with one minor mismatch (a detail drifts or is dropped), or uses the prompt's setup only loosely. |
| 3 | Keeps the main character or topic but ignores or contradicts an important element of the prompt (the named object, the stated situation, one of two named characters, a gender flip). |
| 2 | Only a superficial link (just the name, or just the kind of animal); the setup is ignored or replaced. |
| 1 | Unrelated to the prompt or flatly contradicts it (a different protagonist, a new story). |

**P — plot coherence** (does the continuation, taken as a story, hang together)

| | |
|---|---|
| 5 | Events follow from one another, characters and objects stay the same, motivations and consequences make sense; a clear thread (and a sensible ending if it ends). |
| 4 | Coherent overall with one small lapse (an unmotivated step, a slightly odd consequence, one unclear reference, a sudden ending). |
| 3 | A thread is recognisable but there are several lapses: non sequiturs, an entity swapped or appearing from nowhere, a contradiction, pointless repetition. |
| 2 | Mostly disconnected: sentences make local sense but do not add up; frequent contradictions, entity confusion or nonsense statements. |
| 1 | No thread at all, or a degenerate loop. |

Rules:

1. Each item is graded on its own against the scale, not against other items.
2. G is about form: nonsense that is grammatical loses points in P, not in G. A contradiction with the prompt loses points in C; a
   contradiction inside the continuation loses points in P.
3. Violations of common sense count in P unless they are ordinary story fantasy.
4. A story that ends by itself while the action is plainly unfinished: that is one lapse in P. If the continuation ends by itself
   after fewer than two sentences, P is at most 3 (there is not enough to show a plot).
5. An empty continuation (the model ended the story immediately): C = 1, P = 1, G not graded; its overall score is 1; such items are
   counted separately.
6. Overall score of an item = mean of G, C and P. Pairwise comparison for the same prompt and temperature: the higher G + C + P
   wins; equal sums are ties (half a win each in the win rate; wins / ties / losses are reported).

Protocol: the 60 graded prompts (drawn at random from the 200 with a fixed seed when the prompts were selected) × 13 sources
(6 models × 2 temperatures + the human continuation) = 780 items. A script gives every item an opaque id, assigns the prompts at
random to 15 batches of 4 prompts (52 items) and shuffles the items inside each batch, so every batch contains every source equally
often; it writes the batches and, separately, the key. The key file is not opened until all grades are saved. Grades are written per
batch with a one-line reason per item. During development only the 12 debugging prompts (never graded) were looked at.

## Results

Pending.
