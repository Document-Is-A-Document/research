"""Task q5: leak check at step 0 (COMMON.md, M17): the untrained two-level model is the count prior alone, so its loss
shows directly whether the windows it is fed were seen by the index.

  python experiments/q5d_leak_check.py [batches=40] [threads=2]
Out: results/q5_leak_check.json
Same model construction as 06d at step 0 (seed 0, d=128, L=1, m=64, prior=1, index = train[:2e8]). Mean loss (bits per
token, every position of random 128-token windows, as the training loop samples them) on
  gradient   train[2e8 : 2.6e8]   (what the gradient steps see; NOT in the index)
  eval       the evaluation stream: after the DATA CONTAMINATION NOTICE split into the stories that are NOT in the
             train file (clean; strict) and the 602 that are verbatim in it (memorised; most of them are in the index)
  index      train[:2e8]          (IN the index: the count features of a position include its own continuation)
Expected without a leak: gradient ~ eval, and index clearly lower (that difference is the size a leak would have).
The training logs print "eval_first40k_bits" next to the training loss; that number is lower than the training
loss at step 0 for two reasons unrelated to leaks: it scores only positions with >= 64 tokens of context, and the
first 40k evaluation tokens are easier than average (worker w7 found the same); it is reproduced here.
"""
import json, math, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
from escape_lm import Head  # noqa: E402

A = dict(batches=40, threads=2)
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = int(v)
torch.set_num_threads(A["threads"])
torch.manual_seed(0); np.random.seed(0)
inf = tc.info()
V = inf["vocab"]
n_index, n_grad, T, BS = 200_000_000, 60_000_000, 128, 64
idx_part, grad_part = tc.load_train(n_index, n_grad)
ev = tc.load_eval().astype(np.int64)
IDX = tc.cached_index(n_index, V)
model = Head(V, 128, 1, T, 64, IDX, 0, True).eval()
R = {"model": "06d construction at step 0: seed 0, d=128, L=1, m=64, prior=1 (untrained: count prior + small random embeddings)",
     "windows": A["batches"] * BS, "window_tokens": T, "bits_per_token": {}}


@torch.no_grad()
def loss_on(arr, seed, lo_score=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.from_numpy(np.ascontiguousarray(arr).astype(np.int64))
    tot = n = 0
    for _ in range(A["batches"]):
        ix = torch.randint(0, len(t) - T - 1, (BS,), generator=g)
        x = torch.stack([t[i:i + T] for i in ix]); y = torch.stack([t[i + 1:i + T + 1] for i in ix])
        lp = model.logp(x, y)[0][:, lo_score:]
        tot += float(-lp.sum()); n += lp.numel()
    return tot / n / math.log(2)


R["bits_per_token"]["gradient_split_all_positions"] = loss_on(grad_part, 1)
R["bits_per_token"]["eval_stream_all_positions"] = loss_on(ev, 2)
R["bits_per_token"]["index_split_all_positions"] = loss_on(idx_part[:60_000_000], 3)
R["bits_per_token"]["gradient_split_positions_with_64_tokens_of_context"] = loss_on(grad_part, 1, 64)
R["bits_per_token"]["eval_stream_positions_with_64_tokens_of_context"] = loss_on(ev, 2, 64)
R["bits_per_token"]["eval_first_40k_tokens_positions_with_64_tokens_of_context"] = loss_on(ev[:40000], 4, 64)
# the evaluation stories by contamination class (DATA CONTAMINATION NOTICE, COMMON.md): the 602 stories that are verbatim
# in the train file ("memorised") against the 1,289 that are not ("clean"; "strict" = also no shared 120-character opening)
flags = json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))
SEP = inf["sep_id"]
st = np.flatnonzero(ev[:-1] == SEP)
assert len(st) == len(flags["dup"])
ends = list(st[1:]) + [len(ev) - 1]
dup = np.asarray(flags["dup"]); near = np.asarray(flags["near"])


def stream(sel):
    """SEP story SEP story ... SEP of the selected evaluation stories (in order)."""
    return np.concatenate([ev[a:b] for a, b, k in zip(st, ends, sel) if k] + [np.asarray([SEP])])


R["bits_per_token"]["eval_CLEAN_stories_all_positions"] = loss_on(stream(dup == 0), 2)
R["bits_per_token"]["eval_STRICT_stories_all_positions"] = loss_on(stream((dup == 0) & (near == 0)), 2)
R["bits_per_token"]["eval_MEMORISED_stories_all_positions"] = loss_on(stream(dup == 1), 2)
# where do the memorised stories sit? count them in the index split by exact token match of the whole story
b = R["bits_per_token"]
R["gradient_minus_eval_clean"] = b["gradient_split_all_positions"] - b["eval_CLEAN_stories_all_positions"]
R["gradient_minus_eval_strict"] = b["gradient_split_all_positions"] - b["eval_STRICT_stories_all_positions"]
R["clean_minus_memorised"] = b["eval_CLEAN_stories_all_positions"] - b["eval_MEMORISED_stories_all_positions"]
R["note"] = ("eval_stream_all_positions mixes clean and memorised stories (contaminated, superseded as a held-out figure); the "
             "held-out figure is eval_CLEAN_stories; the gradient split is not disjoint from the index split at story level "
             "(11% of its stories also occur in the index slice, COMMON.md), which lowers its step-0 loss a little and "
             "works against the two-level model in training")
R["gradient_minus_eval"] = b["gradient_split_all_positions"] - b["eval_stream_all_positions"]
R["size_of_a_leak_eval_minus_index"] = b["eval_stream_all_positions"] - b["index_split_all_positions"]
print(json.dumps(R, indent=1))
json.dump(R, open(os.path.join(ROOT, "results", "q5_leak_check.json"), "w"), indent=1)
