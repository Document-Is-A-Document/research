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

## Reference numbers (worker w7; TinyStories; same evaluation bytes; cloud CPU, one thread, compiled reference engine)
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
