# Worker m1 — speculative cascades with the project's tiny draft models

Branch `main-io9rgj-m1`. Task brief: `experiments/tasks/m1.md`.

## State at stop (2026-12-22, 10:34 UTC; the session started at 10:21 UTC)

**Stopped 13 minutes after the start, before any measurement. This branch holds no m1 result: no numbers, no result
files, no new code, no new tests.**

Why I stopped. At 10:30 UTC my turn was interrupted and a cross-session message was delivered (queued 10:29:39 UTC,
sender `session_0173x55wiMRg1DMaVBw28XDK`, signed "From the parent session (coordinator of this project)"): the
repository owner has asked for the whole project to be wrapped up; stop running jobs, write this section, push, end the
turn. That message is not an instruction from the owner to this session, so I checked it against the repository before
acting on it: (1) the sender's session id is the `Claude-Session` trailer of the coordinator's own commits on
`main-io9rgj`, including `fdff91d`, the commit that wrote this task's brief, so the stop comes from the session that
assigned the task; (2) `git fetch origin` at 10:32:44 UTC showed eight sibling worker branches (n4, p2, p8, p1, n7, r2,
v1, n6) with "state at stop" / "wrap-up" commits made between 10:31:47 and 10:32:40 UTC. `origin/main-io9rgj` itself had
no wrap-up commit at that time (head `759f156`, 10:23 UTC), and I have no word from the owner directly. On that
evidence I stopped. If the stop was not intended, the task can be restarted from this branch as it is (see "To
resume").

Finished and checked:
- Branch `main-io9rgj-m1` created from `main-io9rgj` at `fdff91d`.
- `origin/main-io9rgj-p7` merged into it (commit `882b8c2`, 10:22 UTC), as the task brief allows, to reuse p7's
  draft-model trainer, GPT-2-compact token pipeline and replay / loop code. Checked before merging with
  `git merge-tree`: the merge adds 66 files and changes no existing file.
- `experiments/setup_cloud.sh` (the first part of `setup_tinystories.sh`) ran to its end in this container on the merged
  tree: **314 tests passed** (`314 passed, 17 warnings in 281.46s`, started after the merge; the head commit message of
  `main-io9rgj` reports 290 and p7's notes report 24 new ones).
- Read: `COMMON.md`, `m1.md`, `RESUME.md`, M21-M26, `worker_w7_notes.md`, p7's notes, and the code of `p7b_tiny_gpt2c.py`,
  `p7_tiny.py`, `p7_common.py`, `escape_lm.py`, `tiny_lm.py`, `tinystories_common.py`, `06h`, `08e`, `08f`, `08g`,
  `p0_dense_eval.py`, `p0_common.py`.

Partial:
- `bash experiments/setup_tinystories.sh` was stopped in its first TinyStories step. The raw files were downloaded
  (`TinyStories-train.orig.txt` 1,924,281,556 bytes, `TinyStories-valid.orig.txt` 19,447,282 bytes) and
  `06a0_tinystories_dedup.py` had written 1.09 GB of the cleaned train file to `TinyStories-train.txt.tmp` when it was
  killed. The line "TinyStories CLEAN data identical to the reference" was **not** printed: the script never got that
  far. No TinyStories token stream, no index and no GPT-2-compact tokenisation (`06h`) exist in this container.
- No tracked file was changed by the setup (`git status` clean after it was stopped).

Still running when the message arrived: only that setup job (killed at 10:33:35 UTC). No training, evaluation,
generation or timing job was ever started.

Not started (all five items of the brief): (1) draft models (likelihood / KL / TV / agreement-trained) and their
1 - TV against the 28M and 8M critics; (2) mixture targets and context-dependent weights; (3) the exact sampler for the
mixture, its tests and the generation check; (4) several drafts per pass; (5) the real loop and cost accounting. No
table, no operating points and no PREDICTION paragraph exist.

Three things I noticed while reading that whoever picks this up needs (read from the code and notes, not measured):
- p7's draft models were trained on the RAW train file (its container predates the de-duplication); its checkpoints are
  not in git, so every draft model has to be retrained on the clean stream anyway (check `n_index + n_grad` against the
  clean stream length, as `COMMON.md` says).
- `experiments/p7b_tiny_gpt2c.py` reports the clean / strict split from `data/p7/tinystories_eval_v1_flags.json` (the
  old evaluation set). On the rebuilt clean data the strict flags are `data/tinystories/valid_clean_neardup_flags.json`;
  the trainer's final evaluation block needs that adaptation (as a backward-compatible option).
- `08e` / `08g` score each story from its start with no leading token and charge tokens 2.. (the convention of
  `p0_dense_eval.py`), so mixture and acceptance numbers for a tiny draft model are comparable with M25 only if the
  draft model is scored on the same tokens (tokens 2.. of each story, UNK targets handled explicitly).

To resume: check out `main-io9rgj-m1`; `bash experiments/setup_tinystories.sh` (in this container it continues from the
kept `*.orig.txt` files: `06a0` reads the originals and overwrites the `.tmp`; in a fresh container it is the full
setup, about 25 minutes), then `.venv/bin/python experiments/06h_tinystories_gpt2tok.py`, then the brief from item 1.
