# Worker p0 — clean re-baseline of the TinyStories comparison, and the size of the contamination (IN PROGRESS)

Branch `main-io9rgj-p0`. All timings: **cloud CPU child container (4 vCPU Xeon 2.8 GHz, 15 GB, no GPU), not target hardware**.
Setup line: `TinyStories CLEAN data identical to the reference`.

**Status 05:00 UTC, 2026-12-22.** Done and pushed: count tier (order 4, 5), all five published models, our reference two-level model
(20M gradient tokens, seed 0), each on the clean set, its strict subset, and the old set split by "in train" / "not in train".
Running: two-level 40M, full softmax 20M and 40M; queued: two-level seed 1; then the index-without-copies control and the
decoding-speed session (step 6). `results/reference_table_clean.md` and `results/exp06_summary_clean.json` are regenerated and
pushed after every finished run: rows that exist are final, missing rows are listed as pending at the top of the table.

## Interim answer (seed 0 only; the seed-1 run and the 40M runs are still training)

- **On clean data the two-level tiny model (0.40M-parameter core + 0.85 GB index, 20M gradient tokens) scores 0.761 bits/byte on all
  1,888 clean evaluation stories and 0.783 on the strict subset (1,641 stories); the published TinyStories-1M model scores 0.773 and
  0.789.** Ours is ahead by 0.012 (all) and 0.007 (strict). Worker w7 reported 0.048 on the contaminated set. A margin of 0.007-0.012
  is of the size one seed cannot resolve (w7's own caveat: ~0.01); the seed-1 run will say how much of it is noise.
- **Contamination effect, measured.** The clean pipeline's model scored on w7's old evaluation set gives 0.732 (w7: 0.735), i.e. it
  reproduces the old headline. Split by story: on the 602 stories that are verbatim in the train file it is 0.669 against 0.798 for
  the published 1M model (0.129 better); on the 1,289 stories that are not, 0.759 against 0.776 (0.017 better). The in-train stories
  therefore shifted the whole-set comparison by 0.034 bits/byte: about two thirds of the old 0.048-0.051 margin was the leak.
  For the count tier the effect is larger (order 5: 0.082 on the whole old set, 0.268 on the in-train stories); for the published
  3M and 8M models it is zero within 0.008, as it must be for models that cannot store the stories.
- The 50 in-train stories whose single remaining copy lies beyond token 260M of the clean stream (seen by neither our index nor our
  gradient training) behave like stories that are not in train: ours 0.641, published 1M 0.647.

The complete notes (speed in one session, the vocabulary split, all runs, commands, failures) replace this file when the runs are done.
