# Worker briefing (common to all phase-2 tasks)

You are a worker in a multi-session research project on efficient language-model inference. A parent session coordinates by reading your branch; you run ONE assigned task in your own cloud container (4 vCPU, ~15 GB RAM, no GPU). The repository owner has explicitly asked for parallel workers running unattended for many hours; nobody is at the keyboard, so never wait for a human and never use a tool that needs someone's approval.

## Read first
`research/RESUME.md`; the sections of `research/MATHEMATICAL_RESULTS.md` named in your task; `results/worker_w7_notes.md` (the TinyStories pipeline, conventions, how the published models must be fed and scored, caveats); then the code named in your task.

## Setup (about 25 min)
`bash experiments/setup_tinystories.sh` from the repository root (Python env, TinyStories download, the fixed evaluation set, 8k BPE, token streams, the 200M-token successor index). It prints whether your data is identical to the reference; put that line in your notes. Tasks that need the published models' tokens also run `.venv/bin/python experiments/06h_tinystories_gpt2tok.py` (GPT-2 tokenisation with ids compacted to the tokens that occur; about 10 minutes; written by the parent and run once: check its output file `results/exp06h_tinystories_gpt2tok.json` for sanity and fix the script if something is wrong, saying what you fixed).

## Hard rules
- Never fabricate or estimate a measurement. Report only numbers your runs produced; a failed or shortened run is reported as such with its token count.
- Every timing is "cloud CPU child container, not target hardware"; say so in machine labels and notes. Decoding timings: 1 thread, nothing else running, best of 3 and a repeat (these shared machines vary by 10-25% between runs; time things you want to compare in one session, interleaved).
- Memory: ~15 GB in total. An index build over 200M tokens peaks at ~8.6 GB: never two at once; cached indexes in `data/idx` are loaded, not rebuilt. Total threads <= 4.
- Long jobs: `nohup` into `logs/*.log`, poll with `sleep` of at most 9 minutes per command. Your turn must NOT end while jobs are running or deliverables are unpushed; if there is nothing to do but wait, sleep and poll again.
- Do not use send_message, update_environment or any tool that asks for permission (the request would block you for hours). Communication is: commit and push to your designated branch; the parent reads it.
- Do not edit anything under `research/` and do not change existing results files or the default behaviour of existing code; add new files or backward-compatible options, and say what you changed. All tests in `tests/` must pass; new model or decoding code needs tests (causality: changing tokens after position t must not change any output for positions <= t; probabilities sum to 1 over the vocabulary; a compiled decoding path reproduces the PyTorch model's greedy tokens).
- Leak safety (M17): count statistics (index, n-gram tables) come from one part of the token stream, gradient training from a disjoint later part; nothing is tuned on the evaluation set. At step 0 training loss and held-out loss must be close.
- If something crashes, diagnose and fix it; note the fix. A negative result is a valid result: report it with the numbers and your best explanation.
- Commit and push after every finished run or step (results JSON + an updated `results/worker_<id>_notes.md`), so partial progress is always on the branch. Everything must be pushed by the deadline in your task (check `date -u`).

## Deliverable
New code + tests, `results/*.json`, and `results/worker_<id>_notes.md`: the design as built, exact commands, wall-clock, tables of key numbers, anything suspicious, and your honest reading.

## DATA CONTAMINATION NOTICE (2026-12-22 ~03:00 UTC) — read before trusting any TinyStories number
An audit (`research/AUDIT_SESSION2.md`) found that 30% of the TinyStories validation stories occur verbatim in the train file (602 of the 1,891 evaluation stories used so far) and that 15% of train stories repeat an earlier train story. An n-gram index over the raw train file therefore CONTAINS a third of the evaluation text. Every TinyStories number produced from the raw files, including the reference table below, is on contaminated data and is superseded.
- The fix is `experiments/06a0_tinystories_dedup.py` (now part of `experiments/setup_tinystories.sh`): it removes repeated train stories and removes from the validation file every story that occurs in train; all later scripts then read clean files unchanged. If your container was set up before the fix: `git fetch origin main-io9rgj && git merge --no-edit origin/main-io9rgj`, then re-run `bash experiments/setup_tinystories.sh` (it deletes the old token streams and indexes, de-duplicates, re-tokenises and rebuilds the index; ~20 min), re-run `06h` if you use GPT-2 tokens, and redo your runs on the clean data. Label anything measured before as "contaminated data, superseded" in your notes; do not delete it.
- **Alternative for work already done on the raw files (no rebuild, no retraining):** `results/tinystories_eval_v1_flags.json` (made by `experiments/06a1_eval_v1_flags.py`) flags each of the 1,891 original evaluation stories, in order: `dup` = 1 if the story is verbatim in the raw train file, `near` = 1 if it shares its first 120 normalised characters with a train story. Re-score existing checkpoints on the CLEAN stories (dup = 0: 1,289 stories, 1,042,199 bytes) and on the STRICT ones (dup = 0 and near = 0: 1,133 stories, 915,266 bytes), with the same bits/byte convention restricted to those stories; make the clean number the headline and keep the all-stories number beside it labelled "contaminated". Prompts for generation or speculation experiments must come from stories with dup = 0. This removes the evaluation leak; it leaves the smaller training-side flaw (11% of gradient-slice stories also occur in the index slice), which works against the two-level model and must be stated. Reference numbers for the published models and the standard two-level model on the same clean stories: worker p0's table (the section on the original evaluation set split by duplicates).
- The clean train stream has 386,421,480 tokens (8k BPE) instead of 458,320,100: check `n_index + n_grad` against the stream length.
- Report every evaluation number twice: on all evaluation stories of the clean set, and on the strict subset without near-duplicates (`data/tinystories/valid_clean_neardup_flags.json`: 1 = the story shares its first 120 normalised characters with a train story; the evaluation stories are the first entries, in order). Conclusions must hold on both.
- Clean reference numbers for the published models and for our reference models are being produced by worker p0 (branch `main-io9rgj-p0`, file `results/reference_table_clean.md`); until they exist, compare within your own container and do not quote the old table.
- The same audit found that 6.4% of WikiText-103 test tokens lie inside spans of 32 or more tokens that occur verbatim in the train split (a property of the standard split). WikiText tasks: report headline numbers also on the test tokens outside such spans (worker a1 provides `implementations/overlap_mask.py`; if it is not on `main-io9rgj` yet, write the mask yourself: hash every 32-token window of train, mark test positions covered by a matching window).

## Reference numbers — CONTAMINATED, kept for the record only (worker w7; TinyStories; same evaluation bytes; cloud CPU, one thread, compiled reference engine)
| Model | bits/byte | bytes/s | multiply-adds per byte |
|---|---|---|---|
| Published TinyStories-1M (GPT-Neo d=64, 8 layers, 50,257-token vocabulary) | 0.783 | 4,730-4,866 | 865k |
| Published TinyStories-3M (d=128, 8 layers) | 0.627 | 2,590 | 1,918k |
| Published TinyStories-8M (d=256, 8 layers) | 0.524 | 715 | 4,590k |
| Published TinyStories-28M / -33M | 0.461 / 0.467 | 242 / 183 | 12.2M / 16.0M |
| Count tier alone, Kneser-Ney order 4 / 5 on 200M tokens | 0.884 / 0.815 | - | - |
| Ours, full softmax, d=128, 2 layers, 8,192-token vocabulary, 20M gradient tokens | 0.831 | 16,936 | 341k |
| Ours, two-level short-list model, d=128, 2 layers, 64 candidates, 0.81 GB index, 20M gradient tokens | 0.735 | 36,800-40,300 | 118k |
| Same, 40M gradient tokens | 0.701 | 48,200 | 119k |
| Same, d=256, 2 layers, 20M gradient tokens | 0.709 | 9,300-10,500 | 421k |
