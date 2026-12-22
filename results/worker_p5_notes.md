# Worker p5 — a global trunk that runs once every K tokens + the tiny local decoder

Branch `main-io9rgj-p5`. All timings: **cloud CPU child container (4 vCPU Xeon 2.1 GHz, 15 GB, no GPU), not target hardware**.
One seed per model. Status: IN PROGRESS (this file is rewritten after every finished step; the last section says what is running).

Setup: `bash experiments/setup_tinystories.sh` printed **"TinyStories data identical to the reference"**; 94 existing tests passed; the 200M-token successor index was built in 90 s (0.812 GB, peak RSS 8.86 GB).

## Design as built

Code: `implementations/trunk_lm.py` (model), `implementations/trunk_infer.py` (compiled decoding), `experiments/p5_trunk_train.py`, `experiments/p5_trunk_cpu_inference.py`, `experiments/p5_trunk_diag.py`, `experiments/p5_run_timing.sh`, `tests/test_trunk.py`.

- Blocks of K tokens aligned with the window start. Trunk input for block b: the K token embeddings (the local model's own tied table E, read without gradient) concatenated and mapped by a matrix W_in (K·d → D), plus a block-position embedding. Trunk: pre-norm transformer over block positions (the `Block` of `tiny_lm.py`, D=256, 4 layers, 8 heads), causal, final LayerNorm.
- Injection: the local decoder's input at position t is `E[x_t] + pos[t] + s·P_r·G_{j-1}`, where j is the block of the token being predicted (x_{t+1}), r its place in that block, G_{j-1} the trunk state after blocks 0..j-1 (it has read x_0..x_{jK-1}, all ≤ t), P a matrix D → K·d (one d-vector per place in the block), zero at the start, and s a fixed scale 1/16 = D^-1/2 (why: next section). At r=0 the trunk state already contains the current token; at r=K-1 it is K-1 tokens stale.
- Local decoder: `escape_lm.Head` unchanged (tiny_lm core d=128, 2 layers, 64-candidate shortlist head with count prior, ESCAPE unit, tail). The `Head` object is used as is; only the function producing its hidden states is replaced, so `Head.logp` and every diagnostic of 06d apply literally. Local attention is plain causal attention over the window (T=256 tokens for the trunk models; 128 for the tiny reference).
- K=0 is exactly `escape_lm.Head`; K=1 runs the trunk at every token (a plain larger model under the same head).
- Cost per generated token (multiply-adds, attention over the caches ignored as elsewhere in the repository): `L·12·d² + (Lt·12·D² + 2·K·d·D)/K + 65·d + tail_rate·8192·d`. With d=128, L=2, D=256, Lt=4: local 393k, trunk 3.146M + 0.262M per call = 852k per token at K=4, 459k at K=8.
- Decoding (`trunk_infer.py`): exact greedy. Both networks run through the EXISTING step functions, unchanged (`tiny_infer.step` / `tiny_infer_fast.step_fast`): the local step is given a working copy of the position table whose row t holds `pos[t] + s·P_r·G`, the trunk step a one-row zero "embedding" and a working position table whose row b holds `pos_trunk[b] + W_in[block b]`. The trunk has its own KV cache over blocks and runs once when the last token of a block is known, before the local step of that token. The head code is that of `generate_escape(_fast)`.
- Training loss: `TrunkHead.logp_train` gives the same log-probabilities and gradients as `Head.logp` (tested) but forms the V×d product only at positions whose target is outside the shortlist (7% on TinyStories), and computes the 64 candidate logits with a small compiled kernel instead of gathering a [positions, 64, d] tensor. Same loss, 4.1× faster per step for the tiny model on 4 threads (636 → 155 ms per 8,192 tokens).

## Tests (`tests/test_trunk.py`, 51 tests; whole suite 145 passed)

K=0 equals `Head` bit for bit; every K starts as the tiny model (P=0); training loss and its gradients equal `Head.logp`; the distribution sums to 1 over the vocabulary; **causality**: changing every token after position t leaves the trunk states of complete blocks, the injected vectors, the hidden states and the whole distribution at positions ≤ t unchanged (K=1,2,4,8, with whole and ragged windows), and the injection does react to a token K positions back; **compiled decoding**: both engines reproduce the PyTorch model's exact greedy tokens (K=1,2,4,8; prompts of 1, 5, 8 tokens; escape firing almost always / almost never; with and without the int8 tail screen), their teacher-forced hidden states match PyTorch at every position and differ from the trunk-less pass from the first complete block on; K=0 engines return the tokens of `generate_escape`; re-decoding from any prefix of a greedy continuation continues identically.

## Results

(filled in below as runs finish)
