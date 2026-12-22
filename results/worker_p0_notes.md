# Worker p0 — clean re-baseline of the TinyStories comparison (IN PROGRESS)

Branch `main-io9rgj-p0`. All timings: **cloud CPU child container (4 vCPU Xeon 2.8 GHz, 15 GB, no GPU), not target hardware**.

Status 03:22 UTC, 2026-12-22: setup done ("TinyStories CLEAN data identical to the reference"); count tier and the published 1M / 3M
models are scored on clean data; published 8M / 28M / 33M and our five training runs are running. The table
`results/reference_table_clean.md` (machine-readable `results/exp06_summary_clean.json`) is regenerated and pushed after every
finished run; rows that exist are final, missing rows are listed as pending at its top. Full notes follow when the runs are done.
