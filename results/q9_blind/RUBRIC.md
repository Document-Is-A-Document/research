# Rubric for grading story continuations

(Copy of the rubric in `results/worker_q9_notes.md`, fixed before grading. This file is what a grader reads.)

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

## How to record grades

One JSON object per line, one line per item, in the order of the batch file:

    {"id": "<item id>", "g": 4, "c": 5, "p": 3, "note": "<the main reason for the scores, at most about 12 words>"}

`g` is `null` only for an empty continuation (then `c` = 1 and `p` = 1).
