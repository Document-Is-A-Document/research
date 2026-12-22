# Worker n3: exact commands and wall-clock (UTC, 2026-12-22/23; cloud CPU child container, not target hardware)

Two job queues (`experiments/n3_queue.sh`), each running one job at a time with 2 threads (4 threads in total).

## Before the queues

```
python3 -m venv .venv && uv pip install --python .venv/bin/python numpy numba scipy tokenizers transformers huggingface_hub pyarrow zstandard psutil pytest safetensors torch
snapshot_download('Salesforce/wikitext', allow_patterns=['wikitext-103-raw-v1/*'])   # 4 s
.venv/bin/python experiments/04d_bpe8k.py                                            # 8k BPE + token streams, ~2 min
.venv/bin/python -m pytest tests -q                                                  # 94 passed
OMP_NUM_THREADS=2 ... experiments/04g_escape_softmax.py n3_esc64_prior d=128 L=2 m=64 prior=1 mem_in=0 tokens=2e7 seed=0 index_frac=0.8   # 3,560 s (2 threads, machine shared)
OMP_NUM_THREADS=2 ... experiments/04e_core_memory.py n3_d128L2_dense_grad20 d=128 L=2 mem_in=0 mem_out=0 tokens=2e7 seed=0 train_from=0.8 kn=0 sl=0   # 2,632 s
.venv/bin/python experiments/n3_build_literal_index.py 0.8                            # 101 s, peak RSS 7.4 GB
.venv/bin/python experiments/n3_overlap_report.py                                    # ~4 min
.venv/bin/python experiments/n3_classes.py C=256 sweeps=12   (also C=64, C=1024)      # 54 s / 7 s / ~13 min
experiments/n3_pilot_controls.sh 0.8 "" "t-2,t0" "t-1" "t-2,t-1"                     # model-free pilot, validation only
```

## Queue A

| start | end | command |
|---|---|---|
| 03:39:03 | 03:40:34 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_keys_pass.py kd ckpt=n3_d128L2_dense_grad20.pt part=norm threads=2` |
| 03:40:34 | 03:45:14 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_keys_pass.py kd part=index lo=0 hi=13470592 threads=2` |
| 03:45:14 | 03:45:31 | `OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/n3_build_literal_index.py 0.1` |
| 03:45:31 | 03:53:15 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_codes.py kd t64 tree=64 fit_n=1000000 iters=12 hi=13470592 threads=2` |
| 03:53:15 | 03:54:09 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_codes.py kd t64r tree=64 resid=1 fit_n=1000000 iters=12 hi=13470592 threads=2` |
| 03:54:09 | 03:58:34 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 experiments/n3_pilot_neural.sh 0.1 kd t64 "J;c0;c1" "t,J;t,c0;t,c1" "p,t,J;p,t,c0;p,t,c1" "t,J" "t,c0" "p,t,c0" "J" "c0"` |
| 03:58:34 | 04:03:27 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 experiments/n3_pilot_neural.sh 0.1 kd t64r "J;c0;c1" "t,J;t,c0;t,c1" "p,t,J;p,t,c0;p,t,c1" "t,J" "t,c0" "p,t,c0" "J" "c0"` |
| 04:03:27 | 04:15:35 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 experiments/n3_pilot_controls.sh 0.1 C256 "c-2,c-1,t0" "c-3,c-2,c-1,t0" "c-1,t0" "c-2,c-1,c0" "c-3,c-2,c-1,c0" "c-2,t-1,t0" "c-3,c-2,t-1,t0"` |
| 04:15:35 | 04:28:12 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 experiments/n3_pilot_controls.sh 0.1 "" "t-2,t0" "t-1" "t-2,t-1" "t-3,t-2,t0" "t-3,t-1,t0" "t-3,t0" "t-3,t-2,t-1,t0"` |
| 04:28:12 | 04:32:58 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_codes.py kd t32 K=1024 tree=32 fit_n=1000000 iters=12 hi=13470592 threads=2 && experiments/n3_pilot_neural.sh 0.1 kd t32 "J;c0;c1"` |
| 04:32:58 | 04:43:14 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_codes.py kd t128 K=16384 tree=128 fit_n=2000000 iters=12 hi=13470592 threads=2 && experiments/n3_pilot_neural.sh 0.1 kd t128 "J;c0;c1"` |
| 04:43:14 | 04:43:48 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_lists.py cs1 kind=pat "pat=t-2,t0;t-3,t-1,t0;t-3,t-2,t0" index_frac=0.8 top=64` |
| 04:43:48 | 04:45:25 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_lists.py cs2 kind=pat "pat=c-1,t0;c-2,c-1,t0;c-3,c-2,c-1,t0" cls=C256 index_frac=0.8 top=64` |
| 04:45:25 | 04:45:32 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python experiments/n3_train.py ctl_skip_s0 src=cs1 c=16 seed=0 "machine=cloud CPU child container, not target hardware"` |
| 04:45:32 | 05:43:45 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python experiments/n3_train.py ctl_class_s0 src=cs2 c=16 seed=0 "machine=cloud CPU child container, not target hardware"` |
| 05:43:45 | 05:54:37 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_tail_check.py base=n3_esc64_prior.pt key=kd pq=t64 index_frac=0.8 alpha=4` |
| 05:54:37 | 06:15:03 | `for S in "fz_dense_base src= c=0" "fz_dense_nk src=nkd c=16" "fz_dense_ctl src=cs2 c=16"; do OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python experiments/n3_train.py $S init=n3_d128L2_dense_grad20.pt freeze_core=1 tokens=3e6 lr=3e-2 "machine=cloud CPU child container, not target hardware" \| grep -E "^valid\|^test\|^grad\|core" ; done` |
| 06:15:03 | 06:15:51 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_lists.py cs1 kind=pat "pat=t-2,t0;t-3,t-1,t0;t-3,t-2,t0" index_frac=0.8 top=64 minc=2` |
| 06:15:52 | 07:13:51 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python experiments/n3_train.py ctl_skip_s0 src=cs1 c=16 seed=0 "machine=cloud CPU child container, not target hardware"` |
| 07:13:51 | 08:11:12 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python experiments/n3_train.py ctl_class_s1 src=cs2 c=16 seed=1 "machine=cloud CPU child container, not target hardware"` |
| 08:11:12 | 09:10:15 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python experiments/n3_train.py nk_s1 src=nkd c=16 seed=1 "machine=cloud CPU child container, not target hardware"` |
| 09:10:15 | 09:39:04 | `for S in "fr_ens src= c=0 aux=n3_d128L2_dense_grad20.pt" "fr_nkd_c0 src=nkd c=0" "fr_nkd_ctl src=nkd+cs2 c=16" "fr_nk2_ctl src=nk2+cs2 c=16"; do OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python experiments/n3_train.py $S init=n3_esc64_prior.pt freeze_core=1 tau=1 tokens=3e6 lr=3e-2 "machine=cloud CPU child container, not target hardware" \| grep -E "^valid\|^test\|^grad\|core" ; done` |
| 09:39:04 | 09:40:55 | `OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/n3_build_literal_index.py 0.4 0.2; for F in 0.4 0.2 0.1; do OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_lists.py cs2 kind=pat "pat=c-1,t0;c-2,c-1,t0;c-3,c-2,c-1,t0" cls=C256 index_frac=$F top=64; done` |
| 09:40:55 | (running) | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python experiments/n3_train.py ctl_class_i0.4 src=cs2 c=16 seed=0 index_frac=0.4 "machine=cloud CPU child container, not target hardware"` |

## Queue B

| start | end | command |
|---|---|---|
| 03:54:05 | 03:55:45 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_keys_pass.py k2 ckpt=n3_esc64_prior.pt part=norm threads=2` |
| 03:55:45 | 04:01:30 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_keys_pass.py k2 part=index lo=0 hi=13470592 threads=2` |
| 04:01:30 | 04:02:15 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_codes.py k2 t64 tree=64 fit_n=1000000 iters=12 hi=13470592 threads=2` |
| 04:02:15 | 04:03:05 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_codes.py k2 t64r tree=64 resid=1 fit_n=1000000 iters=12 hi=13470592 threads=2` |
| 04:03:05 | 04:07:25 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 experiments/n3_pilot_neural.sh 0.1 k2 t64 "J;c0;c1" "J" "c0" "t,J;t,c0;t,c1"` |
| 04:07:25 | 04:43:09 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_keys_pass.py kd part=index lo=13470592 threads=2` |
| 04:43:09 | 04:48:00 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_baselines.py dense=n3_d128L2_dense_grad20.pt index_frac=0.8 orders=4,5` |
| 04:48:00 | 04:50:26 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_train.py base_s0 src= init=n3_esc64_prior.pt tokens=0 "machine=cloud CPU child container, not target hardware" \| grep -E "^valid\|^test\|^grad"` |
| 04:50:26 | 04:53:45 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_codes.py kd t64 fit=0 hi=-1 threads=2` |
| 04:53:45 | 04:54:04 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_lists.py nkd kind=nk key=kd pq=t64 "levels=J;c0;c1" index_frac=0.8 top=64` |
| 04:54:04 | 05:56:23 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python experiments/n3_train.py nk_s0 src=nkd c=16 seed=0 "machine=cloud CPU child container, not target hardware"` |
| 05:56:23 | 06:00:52 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_baselines.py dense=n3_d128L2_dense_grad20.pt index_frac=0.8 orders=5` |
| 06:00:52 | 07:07:28 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python experiments/n3_train.py ens_s0 src= aux=n3_d128L2_dense_grad20.pt seed=0 "machine=cloud CPU child container, not target hardware"` |
| 07:07:28 | 07:25:44 | `for S in "fzt_dense_base src= c=0" "fzt_dense_nk src=nkd c=16" "fzt_dense_ctl src=cs2 c=16"; do OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python experiments/n3_train.py $S init=n3_d128L2_dense_grad20.pt freeze_core=1 tau=1 tokens=3e6 lr=3e-2 "machine=cloud CPU child container, not target hardware" \| grep -E "^valid\|^test\|^grad\|core" ; done` |
| 07:25:44 | 08:04:38 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_keys_pass.py k2 part=index lo=13470592 threads=2` |
| 08:04:38 | 08:07:34 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_codes.py k2 t64 fit=0 hi=-1 threads=2` |
| 08:07:34 | 08:07:55 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_lists.py nk2 kind=nk key=k2 pq=t64 "levels=J;c0;c1" index_frac=0.8 top=64` |
| 08:07:55 | 08:46:31 | `for S in "fr_base src= c=0" "fr_nk2 src=nk2 c=16" "fr_ctl src=cs2 c=16" "fr_nk2_c0 src=nk2 c=0" "fr_ctl_c0 src=cs2 c=0" "fr_nkd src=nkd c=16"; do OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python experiments/n3_train.py $S init=n3_esc64_prior.pt freeze_core=1 tau=1 tokens=3e6 lr=3e-2 "machine=cloud CPU child container, not target hardware" \| grep -E "^valid\|^test\|^grad\|core" ; done` |
| 08:46:31 | 08:48:00 | `OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/n3_build_literal_index.py 0.4 0.2` |
| 08:48:00 | 08:48:22 | `for F in 0.4 0.2 0.1; do OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/n3_lists.py nkd kind=nk key=kd pq=t64 "levels=J;c0;c1" index_frac=$F top=64; done` |
| 08:48:22 | 09:47:37 | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python experiments/n3_train.py nk_i0.4 src=nkd c=16 seed=0 index_frac=0.4 "machine=cloud CPU child container, not target hardware"` |
| 09:47:37 | (running) | `OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python experiments/n3_train.py nk_i0.2 src=nkd c=16 seed=0 index_frac=0.2 "machine=cloud CPU child container, not target hardware"` |

