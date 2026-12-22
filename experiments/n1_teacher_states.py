"""EXP-n1a (worker n1): heavy-lane states. Final hidden state (ln_f output = input of the output projection) of a
frozen published TinyStories model, teacher-forced, stored as float16 memory maps aligned with the GPT-2-compact
token streams of experiments/06h (CLEAN TinyStories).

  python experiments/n1_teacher_states.py MODEL WHAT [n_index=2e8 n_grad=2e7 n_val=4e5 threads=4 max_pos=8192
                                                      chunk=4000 limit_tokens=0 states=1 taps=4,6 machine=...]
     taps   also store the residual stream after these blocks (1-based, not normalised), only at the positions that
            can be a lag source for K = 8, 16, 32 (n1_common.tap_rows) -> data/n1/h_<MODEL>_<WHAT>_tap<i>.npy
     MODEL  1M | 3M | 8M | 28M | 33M
     WHAT   eval  the evaluation stream; also SCORES the model: bits of story tokens 2.. computed (a) from the
                  float32 state and (b) from the stored float16 state through the model's own output projection
                  (states=0: score only, nothing stored)
            grad  the gradient slice [g0, g1) of the train stream (n1_common.slices); resumable, written in
                  stream order chunk by chunk; limit_tokens stops early (the prefix that is done is usable)
            val   the validation slice [g1, v1)
Feeding (results/worker_w7_notes.md): every story on its own from its first token, no leading token, context =
the whole story so far (the convention under which the published models' bits/byte are known: tokens 2.. charged).
The state stored at a story token is the state after reading the story up to and including that token; rows at
separator positions are zero and are never used (n1_common.lag_sources never points at them).
Out: data/n1/h_<MODEL>_<WHAT>.npy (float16 [positions, d]), data/n1/h_<MODEL>_<WHAT>.json (progress, throughput),
     eval: data/n1/bits_<MODEL>_eval.npy (float32 [len(eval)-1, 2]: bits from float32 / from float16 states; NaN
     where the token is not scored) and results/n1_teacher_<MODEL>_eval.json.
Timings: cloud CPU child container, not target hardware.
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import n1_common as nc  # noqa: E402
from heavy_lane import load_published, batches_by_length  # noqa: E402

MODEL, WHAT = sys.argv[1], sys.argv[2]
A = dict(n_index=2e8, n_grad=2e7, n_val=4e5, threads=4, max_pos=8192, chunk=4000, limit_tokens=0, states=1, taps="",
         machine="cloud CPU child container, not target hardware")
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
torch.set_num_threads(int(A["threads"]))
os.makedirs(nc.N1, exist_ok=True)
model, trunk = load_published(MODEL, ROOT)
d = trunk.d
cmap = nc.load_map()
TAPS = tuple(int(v) for v in A["taps"].split(",") if v)             # e.g. taps=4,6: also store the residual stream after these blocks
EVERY = 8                                                           # ... at story positions 7, 15, 23, ... (n1_common.tap_rows)
out_npy = os.path.join(nc.N1, f"h_{MODEL}_{WHAT}.npy")
tap_npy = lambda i: os.path.join(nc.N1, f"h_{MODEL}_{WHAT}_tap{i}.npy")
out_json = os.path.join(nc.N1, f"h_{MODEL}_{WHAT}.json")


def pad(seqs):
    x = torch.zeros((len(seqs), max(len(s) for s in seqs)), dtype=torch.long)
    for r, s in enumerate(seqs):
        x[r, :len(s)] = torch.as_tensor(np.asarray(s), dtype=torch.long)
    return x


def check_against_hf(seqs):
    """own forward vs the HF module on one batch (max abs difference of the final hidden state)."""
    x = pad(seqs)
    with torch.no_grad():
        ref = model.transformer(input_ids=x).last_hidden_state
    mine = trunk.hidden(x)
    m = 0.0
    for r, s in enumerate(seqs):
        m = max(m, float((ref[r, :len(s)] - mine[r, :len(s)]).abs().max()))
    return m, float(ref.abs().mean())


if WHAT == "eval":
    from tokenizers import Tokenizer
    from huggingface_hub import hf_hub_download
    tk = Tokenizer.from_file(hf_hub_download("openai-community/gpt2", "tokenizer.json", local_dir=os.path.join(ROOT, "models", "gpt2-tokenizer")))
    st = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
    ids = [np.asarray(e.ids, dtype=np.int64) for e in tk.encode_batch(st, add_special_tokens=False)]
    ev = nc.load_eval().astype(np.int64)
    starts = np.cumsum([1] + [len(x) + 1 for x in ids])[:-1]                 # stream position of each story's first token
    assert len(ev) == 1 + sum(len(x) + 1 for x in ids), "eval stream and eval stories disagree"
    n_unk = 0
    for s0, x in zip(starts, ids):                                           # the compact stream is these very tokens
        c = ev[s0:s0 + len(x)]
        assert ev[s0 + len(x)] == nc.SEP
        ok = c != nc.UNK
        assert (cmap[c[ok]] == x[ok]).all()
        n_unk += int((~ok).sum())
    assert max(len(x) for x in ids) <= trunk.max_pos
    lens = np.array([len(x) for x in ids])
    G = np.lib.format.open_memmap(out_npy, mode="w+", dtype=np.float16, shape=(len(ev), d)) if int(A["states"]) else None
    rowmap, n_rows = nc.tap_rows(ev, EVERY)
    GT = [np.lib.format.open_memmap(tap_npy(i), mode="w+", dtype=np.float16, shape=(n_rows, d)) for i in TAPS]
    bits = np.full((len(ev) - 1, 2), np.nan, dtype=np.float32)
    hf_diff, hf_scale = check_against_hf([ids[i] for i in np.argsort(lens)[-3:]])
    print("own forward vs HF: max abs diff", hf_diff, "mean abs value", hf_scale, flush=True)
    W = model.lm_head.weight.detach()
    correct = np.zeros(2, dtype=np.int64)
    t0 = time.time(); t_trunk = 0.0; n_tok = 0
    bs = batches_by_length(lens, min(int(A["max_pos"]), 2048))               # the logits are positions x 50,257 floats
    for bi, b in enumerate(bs):
        x = pad([ids[i] for i in b])
        t1 = time.time()
        h, tp = trunk.hidden(x, TAPS) if TAPS else (trunk.hidden(x), [])
        t_trunk += time.time() - t1
        h16 = h.to(torch.float16)
        for r, i in enumerate(b):
            n = len(ids[i]); s0 = int(starts[i])
            if G is not None:
                G[s0:s0 + n] = h16[r, :n].numpy()
            if n >= EVERY:
                r0 = int(rowmap[s0 + EVERY - 1])
                for gt, hh in zip(GT, tp):
                    gt[r0:r0 + n // EVERY] = hh[r, EVERY - 1:n:EVERY].to(torch.float16).numpy()
            if n > 1:
                tgt = torch.as_tensor(ids[i][1:])
                for c, hh in enumerate((h[r, :n - 1], h16[r, :n - 1].float())):
                    lg = hh @ W.t()
                    lp = torch.log_softmax(lg, -1).gather(1, tgt[:, None])[:, 0].double()
                    bits[s0:s0 + n - 1, c] = (-lp / math.log(2)).numpy()     # bits[p-1] = bits of the token at stream position p
                    correct[c] += int((lg.argmax(-1) == tgt).sum())
            n_tok += n
        if bi % 50 == 0:
            print(bi, len(bs), round(time.time() - t0), "s", flush=True)
    if G is not None:
        G.flush()
    for gt in GT:
        gt.flush()
    np.save(os.path.join(nc.N1, f"bits_{MODEL}_eval.npy"), bits)
    nb, strict = nc.eval_meta()
    scored = ~np.isnan(bits[:, 0])
    R = {"model": f"roneneldan/TinyStories-{MODEL}", "what": "eval", "machine": A["machine"], "threads": int(A["threads"]),
         "d": d, "layers": trunk.L, "trunk_madds_per_token": trunk.madds_per_token(), "output_layer_madds_per_token": int(W.shape[0] * d),
         "own_forward_vs_hf_max_abs_diff": hf_diff, "hidden_state_mean_abs_value": hf_scale,
         "eval_stories": len(ids), "eval_story_tokens_gpt2": int(lens.sum()), "eval_unk_tokens_in_compact_stream": n_unk,
         "tokens_scored": int(scored.sum()), "top1_from_float32_state": float(correct[0] / scored.sum()),
         "top1_from_float16_state": float(correct[1] / scored.sum()),
         "convention": "story tokens 2.. charged, context = the story so far, no leading token; bits / UTF-8 bytes of all story text",
         "seconds": time.time() - t0, "trunk_seconds": t_trunk, "trunk_tokens_per_s": n_tok / t_trunk}
    for c, nm in enumerate(("from_float32_state", "from_stored_float16_state")):
        z = np.where(scored, bits[:, c], 0.0)
        R[nm] = {"all_eval_stories": nc.score(z, ev, nb), "strict_subset_no_near_duplicates": nc.score(z, ev, nb, strict)}
        for k in R[nm]:
            R[nm][k] = {q: v for q, v in R[nm][k].items() if "first" in q and "mean_bits" not in q or q in ("stories", "utf8_bytes")}
    R["float16_minus_float32_bits_per_byte"] = (R["from_stored_float16_state"]["all_eval_stories"]["bits_per_byte_excl_first_token"]
                                                - R["from_float32_state"]["all_eval_stories"]["bits_per_byte_excl_first_token"])
    json.dump(R, open(os.path.join(ROOT, "results", f"n1_teacher_{MODEL}_eval.json"), "w"), indent=1)
    json.dump({"positions": int(len(ev)), "d": d, "done": True, "taps": list(TAPS), "tap_rows": n_rows, "tap_every": EVERY}, open(out_json, "w"))
    print(json.dumps(R, indent=1), flush=True)
    sys.exit(0)

# ---- gradient / validation slice --------------------------------------------------------------------------------
tr = nc.load_train()
g0, g1, v1 = nc.slices(A["n_index"], A["n_grad"], A["n_val"], tr)
lo, hi = (g0, g1) if WHAT == "grad" else (g1, v1)
stream = np.asarray(tr[lo:hi]).astype(np.int64)
assert stream[-1] == nc.SEP and (lo == 0 or tr[lo - 1] == nc.SEP)
sep_pos = np.flatnonzero(stream == nc.SEP)
st_start = np.r_[0, sep_pos[:-1] + 1]
st_len = sep_pos - st_start
n_st = len(sep_pos)
rowmap, n_rows = nc.tap_rows(stream, EVERY)
P = {"model": MODEL, "what": WHAT, "lo": int(lo), "hi": int(hi), "n_index": int(A["n_index"]), "d": d, "stories": int(n_st),
     "taps": list(TAPS), "tap_rows": n_rows, "tap_every": EVERY,
     "stories_done": 0, "tokens_done": 0, "seconds": 0.0, "story_tokens_done": 0, "stories_longer_than_context": 0,
     "threads": int(A["threads"]), "machine": A["machine"]}
if os.path.exists(out_json) and os.path.exists(out_npy):
    Q = json.load(open(out_json))
    assert (Q["lo"], Q["hi"], Q["d"], Q.get("taps", [])) == (P["lo"], P["hi"], P["d"], P["taps"]), "existing state file belongs to another slice"
    P = Q
    G = np.load(out_npy, mmap_mode="r+")
    GT = [np.load(tap_npy(i), mmap_mode="r+") for i in TAPS]
else:
    G = np.lib.format.open_memmap(out_npy, mode="w+", dtype=np.float16, shape=(hi - lo, d))
    GT = [np.lib.format.open_memmap(tap_npy(i), mode="w+", dtype=np.float16, shape=(n_rows, d)) for i in TAPS]
print(MODEL, WHAT, "slice", lo, hi, "stories", n_st, "resume at story", P["stories_done"], flush=True)
if P["stories_done"] == 0:
    P["own_forward_vs_hf_max_abs_diff"], _ = check_against_hf([cmap[stream[st_start[i]:st_start[i] + st_len[i]]] for i in range(3)])
    print("own forward vs HF: max abs diff", P["own_forward_vs_hf_max_abs_diff"], flush=True)
CH = int(A["chunk"])
limit = int(A["limit_tokens"])
while P["stories_done"] < n_st and not (limit and P["tokens_done"] >= limit):
    c0 = P["stories_done"]; c1 = min(n_st, c0 + CH)
    t0 = time.time()
    lens = np.minimum(st_len[c0:c1], trunk.max_pos)
    P["stories_longer_than_context"] += int((st_len[c0:c1] > trunk.max_pos).sum())
    nz = np.flatnonzero(lens > 0)
    for b in batches_by_length(lens[nz], int(A["max_pos"])):
        b = nz[b]
        seqs = [cmap[stream[st_start[c0 + i]:st_start[c0 + i] + lens[i]]] for i in b]
        h, tp = trunk.hidden(pad(seqs), TAPS) if TAPS else (trunk.hidden(pad(seqs)), [])
        h = h.to(torch.float16).numpy()
        tp = [v[:, EVERY - 1::EVERY].to(torch.float16).numpy() for v in tp]
        for r, i in enumerate(b):
            s0 = int(st_start[c0 + i]); n = int(lens[i])
            G[s0:s0 + n] = h[r, :n]
            if n >= EVERY:
                r0 = int(rowmap[s0 + EVERY - 1])
                for gt, v in zip(GT, tp):
                    gt[r0:r0 + n // EVERY] = v[r, :n // EVERY]
    G.flush()
    for gt in GT:
        gt.flush()
    P["stories_done"] = int(c1)
    P["tokens_done"] = int(sep_pos[c1 - 1] + 1)                 # the prefix [lo, lo + tokens_done) is complete
    P["story_tokens_done"] += int(lens.sum())
    P["seconds"] += time.time() - t0
    P["tokens_per_s"] = P["story_tokens_done"] / P["seconds"]
    json.dump(P, open(out_json, "w"), indent=1)
    print(c1, n_st, "stories", P["tokens_done"], "tokens", round(P["seconds"]), "s", round(P["tokens_per_s"]), "tok/s", flush=True)
P["done"] = P["stories_done"] == n_st
json.dump(P, open(out_json, "w"), indent=1)
print(json.dumps(P), flush=True)
