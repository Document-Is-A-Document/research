"""p6 step 2: next-token distributions of a published TinyStories model (the teacher), teacher-forced, stored as
top-k compact ids + probabilities + remaining mass, aligned position by position with the gpt2c token stream.

  python experiments/p6_teacher.py MODEL SPLIT [mode=run|init|summary] [k=64 n_index=2e8 n_grad=2e7 threads=1
                                   shard=0/1 block=1000 max_blocks=0 layout=story machine=...]
     MODEL: 28M | 33M | ...  (HF roneneldan/TinyStories-<MODEL>)
     SPLIT: train -> the gradient slice  tinystories_gpt2c.grad_slice(n_index, n_grad)  (whole stories)
            eval  -> the evaluation stream after its leading separator
     mode=init creates the output files; mode=run fills the blocks of this shard (blocks of `block` stories, block
     b belongs to shard b % S; resumable); mode=summary checks completeness and writes results/p6_teacher_*.json.
Out (data/teacher/<tag>_*.npy, tag = ts_gpt2c_<MODEL>_<SPLIT>_k<k>[_n<n_grad>][_<layout>]; row q <-> target token
     seg[q], where seg = story SEP story SEP ... is the slice):
     _ids uint16 [n, k]   compact ids of the teacher's k most probable next tokens (descending)
     _p   float16 [n, k]  their probabilities
     _rem float32 [n]     1 - sum of the k probabilities (computed before rounding to float16)
     _lpt float32 [n]     natural-log teacher probability of the actual target token (for checks and teacher bits)

Layout fed to the teacher, default "story": one story per sequence, context = the story so far and nothing else,
which is how 06b scored the published models (so the stored distributions are the ones behind the published
models' bits/token in this repository):
     inputs  s_1 ... s_n "\\n"
  target s_{j+1}  <- output after s_j                         (j = 1..n-1)
  target SEP      <- output after s_n, mapped to the student's tokens: the student has ONE end-of-story token where
                     the teacher emits "\\n" then <|endoftext|>. With e = P_T(<|endoftext|> | story "\\n"):
                         P(SEP) = P_T(<|endoftext|>) + P_T("\\n") * e,     P("\\n") = P_T("\\n") * (1 - e)
  target s_1      <- the teacher's output after <|endoftext|> "\\n" (the raw-file layout w7 found the models expect
                     at a story start); it is the same distribution for every story.
  At all other positions <|endoftext|> -> SEP and "\\n" -> "\\n" unchanged (the teacher's "\\n" there may be the
  start of an end-of-story; that mass is NOT moved to SEP because e is only known where the "\\n" is actually fed).
layout=raw : <|endoftext|> "\\n" s_1 ... s_n "\\n" for every story (the training-file layout; targets s_1.., SEP).
layout=bare: the story alone; only targets s_2.. are filled (exactly 06b; used as a check).
GPT-2 tokens that never occur in the train file have no compact id: their mass is part of the remainder
(the top-k is taken over the compact vocabulary; probabilities are normalised over all 50,257 GPT-2 tokens).
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_gpt2c as tg  # noqa: E402

EOT, NL = tg.GPT2_EOT, tg.GPT2_NL
OUT = os.path.join(ROOT, "data", "teacher")
LAYOUTS = {"story": ([], [NL]), "raw": ([EOT, NL], [NL]), "bare": ([], [])}


def n_rows(n, layout):
    """(output rows used, rows before the end-of-story row) for a story of n tokens."""
    return {"story": (n + 1, n - 1), "raw": (n + 2, n), "bare": (n - 1, n - 1)}[layout]


def build_inputs(stories, layout="story"):
    """stories: list of int arrays (GPT-2 ids). Returns padded input x [B, Tmax] (pad = EOT) and, per story,
    (first output index, number of output rows used):
      story: inputs s_1..s_n NL          rows 0..n     targets s_2..s_n, SEP, and the row that gives e
      raw  : inputs EOT NL s_1..s_n NL   rows 1..n+2   targets s_1..s_n, SEP, and the row that gives e
      bare : inputs s_1..s_n             rows 0..n-2   targets s_2..s_n"""
    pre, post = LAYOUTS[layout]
    T = max(len(s) for s in stories) + len(pre) + len(post)
    x = np.full((len(stories), T), EOT, dtype=np.int64)
    spans = []
    for r, s in enumerate(stories):
        x[r, :len(pre)] = pre; x[r, len(pre):len(pre) + len(s)] = s; x[r, len(pre) + len(s):len(pre) + len(s) + len(post)] = post
        spans.append((1 if layout == "raw" else 0, n_rows(len(s), layout)[0]))
    return x, spans


class Heads:
    """The teacher's output layer split into the compact vocabulary (columns in compact-id order) and the GPT-2
    tokens that have no compact id, so that the top-k is taken directly over compact ids while probabilities are
    normalised over all 50,257 tokens. W: [50257, d] output matrix (no bias); cm: compact id -> GPT-2 id."""

    def __init__(self, W, cm):
        cm = np.asarray(cm)
        self.Vc = len(cm)
        cols = cm.copy(); cols[1] = 0
        self.Wc = W[torch.as_tensor(cols, dtype=torch.long)].clone().contiguous()
        self.Wc[1] = 0.0                                          # UNK: no token; its column is masked in __call__
        rest = np.setdiff1d(np.arange(W.shape[0]), cm[cm >= 0])
        self.Wn = W[torch.as_tensor(rest, dtype=torch.long)].clone().contiguous()
        self.c_of = torch.full((W.shape[0],), -1, dtype=torch.long)
        self.c_of[torch.as_tensor(cm[cm >= 0], dtype=torch.long)] = torch.as_tensor(np.flatnonzero(cm >= 0))
        self.n_of = torch.full((W.shape[0],), -1, dtype=torch.long)
        self.n_of[torch.as_tensor(rest, dtype=torch.long)] = torch.arange(len(rest))
        self.nl_c = int(self.c_of[NL])

    def __call__(self, h):
        """h [n, d] -> zc [n, Vc] logits in compact order (UNK = -inf), zn [n, Vn], lse [n] over all tokens."""
        zc = h @ self.Wc.t()
        zc[:, 1] = float("-inf")
        zn = h @ self.Wn.t()
        return zc, zn, torch.logaddexp(torch.logsumexp(zc, 1), torch.logsumexp(zn, 1))

    def logp_of(self, zc, zn, lse, rows, gpt2_ids):
        """log-probability of the GPT-2 tokens gpt2_ids at the given rows."""
        c, n_ = self.c_of[gpt2_ids], self.n_of[gpt2_ids]
        return torch.where(c >= 0, zc[rows, c.clamp_min(0)], zn[rows, n_.clamp_min(0)]) - lse[rows]


def first_token_row(hidden_fn, heads, k):
    """The teacher's distribution of the first token of a story: its output after <|endoftext|> "\\n" (the raw file
    layout). It does not depend on the story. Returns ids [k], p [k], rem and the log-probabilities of all tokens."""
    H = hidden_fn(torch.tensor([[EOT, NL]]))
    zc, zn, lse = heads(H[0, 1:2])
    v, i = zc[0].topk(k)
    p = (v - lse[0]).exp()
    return {"ids": i.numpy().astype(np.uint16), "p": p.numpy(), "rem": float((1.0 - p.double().sum()).clamp_min(0)),
            "lc": zc[0] - lse[0], "ln": zn[0] - lse[0]}


def score_stories(hidden_fn, heads, stories, k, layout="story", first=None, pos_budget=4096, out_chunk=2048):
    """Teacher-forced top-k for a list of stories (GPT-2 id arrays). hidden_fn(x[B,T] int64 tensor) -> [B,T,d];
    heads: a Heads object; first: first_token_row(...) (needed for layout "story"). Returns per story (in the given
    order) a dict with ids [n_t, k] uint16, p [n_t, k] float32, rem [n_t] float64, lpt [n_t] float32 (log teacher
    probability of the target), nlmass [n_t] float32 (teacher probability of "\\n"), where the n_t targets are
    s_1..s_n, SEP (story, raw) or s_2..s_n (bare)."""
    order = np.argsort([len(s) for s in stories], kind="stable")
    res = [None] * len(stories)
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * (len(stories[i]) + 3) > pos_budget:
            batches.append(cur); cur = []
        cur.append(int(i))
    batches.append(cur)
    for bi in batches:
        x, spans = build_inputs([stories[i] for i in bi], layout)
        H = hidden_fn(torch.from_numpy(x))
        g, grp = 0, []                                           # groups of whole stories of <= out_chunk output rows
        for r, i in enumerate(bi):
            if grp and g + spans[r][1] > out_chunk:
                _emit(H, heads, grp, bi, spans, stories, k, layout, first, res); g, grp = 0, []
            grp.append(r); g += spans[r][1]
        if grp:
            _emit(H, heads, grp, bi, spans, stories, k, layout, first, res)
    return res


def _emit(H, heads, grp, bi, spans, stories, k, layout, first, res):
    hv = torch.cat([H[r, spans[r][0]:spans[r][0] + spans[r][1]] for r in grp], 0)
    zc, zn, lse = heads(hv)                                      # the rows of a story are consecutive
    lens = [len(stories[bi[r]]) for r in grp]
    nl_c = heads.nl_c
    nlm = (zc[:, nl_c] - lse).exp()
    o = 0
    for n in lens:                                               # end-of-story composition (see module docstring)
        nr, nb = n_rows(n, layout)
        if layout != "bare":
            end, er = o + nb, o + nb + 1
            le = zc[er, 0] - lse[er]                             # log e = log P_T(<|endoftext|> | story "\n")
            lp_eot, lp_nl = zc[end, 0] - lse[end], zc[end, nl_c] - lse[end]
            lp_cont = lp_nl + torch.log1p(-le.exp().clamp(max=1 - 1e-7))
            zc[end, 0] = torch.logaddexp(lp_eot, lp_nl + le) + lse[end]
            zc[end, nl_c] = lp_cont + lse[end]
            nlm[end] = lp_cont.exp()
        o += nr
    assert o == zc.shape[0]
    vals, idx = zc.topk(k, dim=1)
    p = (vals - lse[:, None]).exp()
    rem = (1.0 - p.double().sum(1)).clamp_min(0.0)
    o = 0
    for r, n in zip(grp, lens):
        s = torch.from_numpy(np.asarray(stories[bi[r]], dtype=np.int64))
        nr, nb = n_rows(n, layout)
        lpt = heads.logp_of(zc, zn, lse, torch.arange(o, o + nb), s[n - nb:])     # targets of the rows before the end row
        sl = slice(o, o + nb + (layout != "bare"))               # ... plus the end row (target SEP)
        if layout != "bare":
            lpt = torch.cat([lpt, (zc[o + nb, 0] - lse[o + nb]).view(1)])
        R = {"ids": idx[sl].numpy().astype(np.uint16), "p": p[sl].numpy(), "rem": rem[sl].numpy(),
             "lpt": lpt.numpy().astype(np.float32), "nlmass": nlm[sl].numpy()}
        if layout == "story":                                    # target s_1: the story-independent first-token row
            c0, n0 = int(heads.c_of[s[0]]), int(heads.n_of[s[0]])
            lp0 = float(first["lc"][c0] if c0 >= 0 else first["ln"][n0])
            R = {"ids": np.concatenate([first["ids"][None], R["ids"]]), "p": np.concatenate([first["p"][None], R["p"]]),
                 "rem": np.concatenate([[first["rem"]], R["rem"]]), "lpt": np.concatenate([[lp0], R["lpt"]]).astype(np.float32),
                 "nlmass": np.concatenate([[float(first["lc"][nl_c].exp())], R["nlmass"]]).astype(np.float32)}
        res[bi[r]] = R
        o += nr


def _trim():
    """give freed heap pages back to the system (with MALLOC_TRIM_THRESHOLD_ set high, glibc never does it itself and
    a shard's resident memory grew by ~0.3 GB per block)."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def tag_of(MODEL, SPLIT, n_grad, layout, k):
    return f"ts_gpt2c_{MODEL}_{SPLIT}_k{int(k)}" + (f"_n{int(n_grad)}" if SPLIT == "train" else "") + ("" if layout == "story" else "_" + layout)


def paths(tag):
    return {s: os.path.join(OUT, f"{tag}_{s}.npy") for s in ("ids", "p", "rem", "lpt")}


def open_teacher(tag, mode="r"):
    P = paths(tag)
    return {s: np.load(P[s], mmap_mode=mode) for s in P}


def segment(SPLIT, n_index, n_grad):
    """the compact-id segment 'story SEP story SEP ...' the rows are aligned with, and its offset in the stream."""
    if SPLIT == "train":
        tr = tg.train_stream()
        a, b = tg.grad_slice(n_index, n_grad, tr)
        return np.ascontiguousarray(tr[a:b]).astype(np.int64), a
    ev = tg.load_eval().astype(np.int64)
    assert ev[0] == 0
    return ev[1:], 1


if __name__ == "__main__":
    MODEL, SPLIT = sys.argv[1], sys.argv[2]
    A = dict(mode="run", k=64, n_index=2e8, n_grad=2e7, threads=1, shard="0/1", block=1000, max_blocks=0, layout="story",
             machine="unlabelled")
    for kv in sys.argv[3:]:
        kk, v = kv.split("=", 1)
        A[kk] = type(A[kk])(float(v)) if isinstance(A[kk], (int, float)) else v
    K, BLOCK, LAY = int(A["k"]), int(A["block"]), A["layout"]
    torch.set_num_threads(int(A["threads"]))
    seg, off = segment(SPLIT, A["n_index"], A["n_grad"])
    starts, lens = tg.story_bounds(seg)
    n = len(seg)
    tag = tag_of(MODEL, SPLIT, A["n_grad"], LAY, K)
    os.makedirs(OUT, exist_ok=True)
    P = paths(tag)
    n_blocks = (len(starts) + BLOCK - 1) // BLOCK
    meta = {"model": f"roneneldan/TinyStories-{MODEL}", "split": SPLIT, "layout": LAY, "k": K, "positions": int(n),
            "stories": int(len(starts)), "stream_offset": int(off), "block_stories": BLOCK, "blocks": int(n_blocks),
            "n_index": int(A["n_index"]), "n_grad": int(A["n_grad"])}
    if A["mode"] == "init":
        if not os.path.exists(P["ids"]):
            np.lib.format.open_memmap(P["ids"], mode="w+", dtype=np.uint16, shape=(n, K))
            np.lib.format.open_memmap(P["p"], mode="w+", dtype=np.float16, shape=(n, K))
            np.lib.format.open_memmap(P["rem"], mode="w+", dtype=np.float32, shape=(n,))
            lp = np.lib.format.open_memmap(P["lpt"], mode="w+", dtype=np.float32, shape=(n,))
            lp[:] = np.nan; lp.flush()                            # NaN = not filled yet
        json.dump(meta, open(os.path.join(OUT, tag + ".json"), "w"), indent=1)
        print("init", meta, flush=True)
        sys.exit(0)

    si, S = [int(v) for v in A["shard"].split("/")]
    prog_path = os.path.join(OUT, f"{tag}_shard{si}of{S}.json")
    if A["mode"] == "summary":
        D = open_teacher(tag)
        lpt = np.asarray(D["lpt"]); filled = ~np.isnan(lpt)
        is_sep = seg == 0
        first = np.r_[True, is_sep[:-1]] & ~is_sep
        rest = ~is_sep & ~first & filled
        bits = -lpt.astype(np.float64) / math.log(2)
        shards = [json.load(open(os.path.join(OUT, f))) for f in sorted(os.listdir(OUT)) if f.startswith(tag + "_shard")]
        R = dict(meta, machine=A["machine"], filled_positions=int(filled.sum()),
                 complete=bool(filled.all() if LAY != "bare" else rest.sum() == (~is_sep & ~first).sum()),
                 tokens_2_onward=int(rest.sum()), teacher_bits_per_token_2_onward=float(bits[rest].mean()),
                 shards=shards, cpu_seconds_total=float(sum(s["seconds"] * s["threads"] for s in shards)),
                 wall_seconds_max_shard=float(max(s["seconds"] for s in shards)) if shards else 0.0)
        if LAY != "bare":
            R.update(mean_bits_first_token=float(bits[first & filled].mean()), mean_bits_end_of_story=float(bits[is_sep & filled].mean()),
                     bits_per_token_all=float(bits[filled].mean()))
        f = np.flatnonzero(filled)
        sub = f[:: max(1, len(f) // 2_000_000)]                   # statistics of the stored rows on <= 2M rows
        ids, p, rem = D["ids"][sub].astype(np.int64), D["p"][sub].astype(np.float64), D["rem"][sub].astype(np.float64)
        hit = ids == seg[sub][:, None]
        R.update(stats_rows=int(len(sub)), mean_topk_mass=float(p.sum(1).mean()), mean_remainder=float(rem.mean()),
                 frac_remainder_above_0p05=float((rem > 0.05).mean()), target_in_topk=float(hit.any(1).mean()),
                 teacher_top1_acc=float(hit[:, 0].mean()), teacher_top1_acc_tokens_2_onward=float(hit[:, 0][rest[sub]].mean()),
                 mean_abs_sum_error=float(np.abs(p.sum(1) + rem - 1).mean()), frac_stored_p_rounded_to_zero=float((p == 0).mean()))
        big = hit & (p > 1e-3)                                    # stored float16 probability of the target vs its float32 log-probability
        R["max_abs_bits_diff_stored_p_vs_lpt_where_p_above_1e-3"] = float(np.abs(-np.log2(p[big]) - np.repeat(bits[sub][:, None], p.shape[1], 1)[big]).max())
        if SPLIT == "eval":
            nb = tg.info()["eval"]["utf8_bytes_story_text"]
            R["bits_per_byte_excl_first_token"] = float(bits[rest].sum() / nb)
            st300 = np.zeros(n, dtype=bool); st300[:starts[300]] = True
            R["first300_stories_bits_per_token_2_onward"] = float(bits[rest & st300].mean())
            R["first300_stories_tokens_2_onward"] = int((rest & st300).sum())
            if LAY != "bare":
                R["first300_mean_bits_first_token"] = float(bits[first & st300].mean())
                R["first300_mean_bits_end_of_story"] = float(bits[is_sep & st300].mean())
        if shards:
            pos = sum(s["positions"] for s in shards)
            R["positions_per_cpu_second"] = pos / max(R["cpu_seconds_total"], 1e-9)
            R["mean_newline_mass_mid_story"] = sum(s["nl_mass_mid"] for s in shards) / max(sum(s["mid_rows"] for s in shards), 1)
        name = f"p6_teacher_{MODEL}_{SPLIT}_k{K}" + (f"_n{int(A['n_grad'])}" if SPLIT == "train" else "") + ("" if LAY == "story" else "_" + LAY)
        json.dump(R, open(os.path.join(ROOT, "results", name + ".json"), "w"), indent=1)
        print(json.dumps({kk: v for kk, v in R.items() if kk != "shards"}, indent=1))
        sys.exit(0)

    from transformers import AutoModelForCausalLM  # noqa: E402
    model = AutoModelForCausalLM.from_pretrained(f"roneneldan/TinyStories-{MODEL}", cache_dir=os.path.join(ROOT, "models", "hf")).eval()
    assert model.config.vocab_size == tg.GPT2_VOCAB and model.lm_head.bias is None
    cm = tg.cmap()
    heads = Heads(model.lm_head.weight.detach(), cm)
    if SPLIT == "eval":                                            # true GPT-2 ids (the stream has UNK for unseen tokens)
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(os.path.join(ROOT, "models", "gpt2-tokenizer", "tokenizer.json"))
        ev_st = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
        gp = [np.asarray(e.ids, dtype=np.int64) for e in tk.encode_batch(ev_st, add_special_tokens=False)]
        assert len(gp) == len(starts) and all(len(g_) == l for g_, l in zip(gp, lens))
        inv = np.full(tg.GPT2_VOCAB, 1, dtype=np.int64); inv[cm[2:]] = np.arange(2, len(cm))
        assert all((inv[g_] == seg[s:s + l]).all() for g_, s, l in zip(gp, starts, lens))
        story_ids = lambda i: gp[i]
    else:
        story_ids = lambda i: cm[seg[starts[i]:starts[i] + lens[i]]].astype(np.int64)
    D = open_teacher(tag, "r+")
    prog = json.load(open(prog_path)) if os.path.exists(prog_path) else {"shard": A["shard"], "next_block_index": 0, "seconds": 0.0, "positions": 0,
                                                                         "stories": 0, "nl_mass_mid": 0.0, "mid_rows": 0}
    prog.update(threads=int(A["threads"]), machine=A["machine"])
    mine = list(range(si, n_blocks, S))
    hidden_fn = lambda x: model.transformer(input_ids=x, use_cache=False)[0]
    done_now = 0
    with torch.no_grad():
        first = first_token_row(hidden_fn, heads, K)
        while prog["next_block_index"] < len(mine):
            b = mine[prog["next_block_index"]]
            t0 = time.time()
            ii = range(b * BLOCK, min((b + 1) * BLOCK, len(starts)))
            res = score_stories(hidden_fn, heads, [story_ids(i) for i in ii], K, LAY, first)
            npos = 0
            for i, r in zip(ii, res):
                q0 = starts[i] if LAY != "bare" else starts[i] + 1
                q1 = q0 + len(r["lpt"])
                D["ids"][q0:q1] = r["ids"]; D["p"][q0:q1] = r["p"].astype(np.float16)
                D["rem"][q0:q1] = r["rem"].astype(np.float32); D["lpt"][q0:q1] = r["lpt"]
                npos += q1 - q0
                mid = r["nlmass"][:lens[i]] if LAY != "bare" else r["nlmass"]
                prog["nl_mass_mid"] += float(mid.sum()); prog["mid_rows"] += int(len(mid))
            for a_ in D.values():
                a_.flush()
            prog["next_block_index"] += 1; prog["seconds"] += time.time() - t0; prog["positions"] += int(npos); prog["stories"] += len(ii)
            json.dump(prog, open(prog_path, "w"))
            done_now += 1
            print(f"shard {A['shard']} block {b}/{n_blocks} positions {prog['positions']} {npos / (time.time() - t0):.0f} pos/s "
                  f"total {prog['seconds']:.0f} s", flush=True)
            del res
            _trim()
            if int(A["max_blocks"]) and done_now >= int(A["max_blocks"]):
                break
    print("shard done" if prog["next_block_index"] >= len(mine) else "stopped early", prog, flush=True)
