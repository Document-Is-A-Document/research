"""Task q6 shared helpers: main index with counts (cached), domain data, base models, evaluation, fine-tuning.

Evaluation is the one of experiments/06d_tinystories_escape.py (windows of T, stride T/2, second half scored, every
token after the first scored once), returned per token so that any breakdown can be computed afterwards.
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
import memwrite as mw  # noqa: E402
from tiny_lm import LM  # noqa: E402

MACHINE = "cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware"
N_INDEX = 200_000_000
D_, L_, T_, M_ = 128, 2, 128, 64
Q6 = os.path.join(ROOT, "data", "q6")
INF = tc.info()
V, SEP = INF["vocab"], INF["sep_id"]
LN2 = math.log(2)


def main_index():
    """(IDX, CNT) of train[:2e8]: IDX is the cached index of tinystories_common.cached_index, CNT its counts."""
    p = os.path.join(ROOT, "data", "idx", f"ts_bpe8k_succ4_counts_{N_INDEX}.npz")
    IDX = tc.cached_index(N_INDEX, V)
    z = np.load(p)
    return IDX, {k: z[k] for k in z.files}


def main_pairs():
    """V x V bigram count matrix of train[:2e8] (cached), the state behind the count tail table."""
    p = os.path.join(ROOT, "data", "idx", f"ts_bpe8k_pairs_{N_INDEX}.npy")
    if os.path.exists(p):
        return np.load(p).astype(np.int64)
    tr, _ = tc.load_train(N_INDEX)
    P = mw.bigram_pairs(tr, V)
    np.save(p, P.astype(np.uint32))
    return P


def base_tail(IDX, TAB, name="q6_tail"):
    model = mw.TailHeadMW(V, D_, L_, T_, M_, IDX, TAB, 0, True)
    model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{name}.pt"), map_location="cpu"))
    return model


def base_cache(IDX, name="q6_cache"):
    from escape_cache_lm import CacheHead
    model = CacheHead(V, D_, L_, T_, M_, IDX, c=16, feats=True, recent=True)
    model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{name}.pt"), map_location="cpu"))
    return model


def set_memory(model, IDX, overlay=None, TAB=None):
    """one call for the three model kinds: neural tail (HeadMW), count tail (TailHeadMW: TAB is its tail table),
    context cache (escape_cache_lm.CacheHead: reads a plain index, so main + overlay is materialised)."""
    if isinstance(model, mw.TailHeadMW):
        model.set_memory(IDX, overlay, TAB)
    elif isinstance(model, mw.HeadMW):
        model.set_memory(IDX, overlay)
    else:
        model.IDX = IDX if overlay is None else mw.materialize(IDX, overlay)


def domains():
    return json.load(open(os.path.join(ROOT, "results", "q6_domains.json")))


def load_domain(dom):
    """-> dict(added, eval, kind, nbytes, name_mask).  dom: d1, d2, d3, or ts (the original evaluation set, no added text)."""
    if dom == "ts":
        return {"eval": tc.load_eval().astype(np.int64), "kind": "stories", "nbytes": INF["eval"]["utf8_bytes_story_text"],
                "added": None, "name_mask": np.load(os.path.join(Q6, "d3_origeval_namemask.npy")) if os.path.exists(os.path.join(Q6, "d3_origeval_namemask.npy")) else None}
    info = domains()[dom]
    D = {"added": np.load(os.path.join(Q6, f"{dom}_added.npy"), mmap_mode="r"), "eval": np.load(os.path.join(Q6, f"{dom}_eval.npy")).astype(np.int64),
         "kind": "stream" if dom == "d2" else "stories", "nbytes": info["eval"]["utf8_bytes"], "name_mask": None}
    if dom == "d3":
        D["name_mask"] = np.load(os.path.join(Q6, "d3_eval_namemask.npy"))
    return D


def base_two_level(IDX, name="q6_base"):
    model = mw.HeadMW(V, D_, L_, T_, M_, IDX, 0, True)
    model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{name}.pt"), map_location="cpu"))
    return model


def base_full(name="q6_full"):
    model = LM(V, D_, L_, T_)
    model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{name}.pt"), map_location="cpu"))
    return model


def logp_fn(model):
    """-> f(x, y) = (log P(y), exact-greedy token, in-shortlist, P(esc), needs-tail) for a HeadMW or a full-softmax LM."""
    if isinstance(model, LM):
        def f(x, y):
            z = model(x)
            lp = torch.log_softmax(z, -1).gather(2, y[..., None])[..., 0]
            zero = torch.zeros_like(lp)
            return lp, z.argmax(-1), zero, zero, zero
        return f

    if isinstance(model, mw.TailHeadMW):
        def f(x, y):
            r = model.logp(x, y)
            return r["lp"], r["exact_tok"], r["in_sl"].float(), r["pesc"], r["tail_wins"].float()
        return f

    def f(x, y):                                               # HeadMW and CacheHead (which returns two more items)
        lp, in_sl, pesc, ht, et, need = model.logp(x, y)[:6]
        return lp, et, in_sl.float(), pesc, need.float()
    return f


@torch.no_grad()
def evaluate(model, arr, limit=0, T=T_):
    """per-token arrays over targets arr[1:]: lp (natural log), top1 (exact greedy correct), in_sl, pesc, need_tail."""
    was = model.training
    model.eval()
    f = logp_fn(model)
    arr = torch.from_numpy(np.asarray(arr[:limit] if limit else arr).astype(np.int64))
    n = len(arr) - 1
    half = T // 2
    starts = list(range(0, n - T + 1, half))
    covered = starts[-1] + T
    lo_of = {s: (0 if s == 0 else half) for s in starts}
    if covered < n:
        starts.append(n - T); lo_of[n - T] = covered - (n - T)
    outs = [np.zeros(n) for _ in range(5)]
    for b in range(0, len(starts), 128):
        st = starts[b:b + 128]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        res = f(x, y)
        res = (res[0].double(), (res[1] == y).double(), res[2].double(), res[3].double(), res[4].double())
        for i, s in enumerate(st):
            lo = lo_of[s]
            for o, r in zip(outs, res):
                o[s + lo:s + T] = r[i, lo:].numpy()
    model.train(was)
    return dict(zip(("lp", "top1", "in_sl", "pesc", "need_tail"), outs))


def summarize(E, D, two_level=True):
    """metrics of an evaluate() result on domain data D (load_domain).  Headline 'bpb':
       stories: bits of story tokens 2.. / all story bytes (the convention of worker w7's table);
       stream (WikiText): all bits / all bytes."""
    arr = D["eval"]
    tg, prev = arr[1:], arr[:-1]
    bits = -E["lp"] / LN2
    R = {"tokens_scored": int(len(bits)), "bits_per_token_all": float(bits.mean()), "top1": float(E["top1"].mean())}
    if D["kind"] == "stories":
        S = tc.split_bits(E["lp"], tg, SEP, D["nbytes"], prev)
        R.update(bpb=S["bits_per_byte_excl_first_token"], bpb_content=S["bits_per_byte_content"],
                 bpb_incl_end_of_story=S["bits_per_byte_incl_end_of_story"], bits_per_token_excl_first=S["bits_per_token_excl_first_token"],
                 bytes_per_content_token=D["nbytes"] / S["content_tokens"])
    else:
        R.update(bpb=float(bits.sum() / D["nbytes"]), bytes_per_token=D["nbytes"] / len(arr))
    if two_level:
        ins = E["in_sl"] > 0.5
        R.update(in_shortlist=float(ins.mean()), bits_per_token_when_in_shortlist=float(bits[ins].mean()),
                 bits_per_token_when_in_tail=float(bits[~ins].mean()) if (~ins).any() else 0.0,
                 share_of_bits_from_tail_positions=float(bits[~ins].sum() / bits.sum()), mean_p_escape=float(E["pesc"].mean()),
                 greedy_needs_tail=float(E["need_tail"].mean()))
        # where the bits go: P(w) = P(no escape) * P(w | list) inside the list, P(escape) * P(w | tail) outside
        pe = np.clip(E["pesc"], 1e-300, 1.0)
        e_bits, ne_bits = -np.log2(pe), -np.log2(np.clip(1.0 - pe, 1e-300, 1.0))
        tail = ~ins
        R["bits_per_token_split"] = {
            "in_list_positions_no_escape": float(ne_bits[ins].sum() / len(bits)),
            "in_list_positions_choice_within_list": float((bits[ins] - ne_bits[ins]).sum() / len(bits)),
            "tail_positions_escape": float(e_bits[tail].sum() / len(bits)),
            "tail_positions_choice_within_tail": float((bits[tail] - e_bits[tail]).sum() / len(bits)),
            "mean_escape_bits_at_tail_positions": float(e_bits[tail].mean()) if tail.any() else 0.0,
            "mean_within_tail_bits_at_tail_positions": float((bits[tail] - e_bits[tail]).mean()) if tail.any() else 0.0}
    if D.get("name_mask") is not None:
        mk = D["name_mask"][1:] > 0
        starts = mk & ~np.r_[False, mk[:-1]]
        R.update(name_tokens=int(mk.sum()), name_occurrences=int(starts.sum()),
                 bits_per_name_occurrence=float(bits[mk].sum() / max(1, starts.sum())),
                 bits_per_byte_from_name_tokens=float(bits[mk].sum() / D["nbytes"]),
                 bits_per_token_non_name=float(bits[~mk].mean()))
        if two_level:
            R["name_tokens_in_shortlist"] = float((E["in_sl"][mk] > 0.5).mean())
            R["first_name_piece_in_shortlist"] = float((E["in_sl"][starts] > 0.5).mean())
        # first piece of the name against the rest; first mention of a name in its story against later mentions
        pos = np.flatnonzero(starts)
        end = np.flatnonzero(mk & ~np.r_[mk[1:], False]) + 1
        story = np.cumsum(arr == SEP)[:-1]
        seen, later, tot = set(), np.zeros(len(pos), dtype=bool), np.zeros(len(pos))
        for j, (p, q) in enumerate(zip(pos, end)):
            key = (int(story[p]), tuple(tg[p:q].tolist()))
            later[j] = key in seen
            seen.add(key)
            tot[j] = bits[p:q].sum()
        R.update(bits_first_piece_of_name=float(bits[pos].mean()), bits_rest_of_name=float((tot - bits[pos]).mean()),
                 first_mentions=int((~later).sum()), later_mentions=int(later.sum()),
                 bits_per_name_first_mention_in_story=float(tot[~later].mean()), bits_per_name_later_mention=float(tot[later].mean()),
                 bits_token_after_a_name=float(bits[np.r_[False, mk[:-1]] & ~mk].mean()))
    return R


def cpu_seconds():
    return time.process_time()


def finetune(model, train, G, lr, seed=0, bs=64, T=T_, which="all", log=None):
    """AdamW fine-tuning on windows sampled from `train` (a numpy token array), G gradient tokens in total.
    Schedule as the base training (linear warm-up, cosine to 5%).  which: 'all' or 'scalars' (two-level only: the prior
    scale, the 4 level offsets and the bias of the escape unit; 6 numbers).  Returns timing and the loss of the first step (before any update)."""
    model.train()
    f = logp_fn(model)
    if which == "scalars":
        params = [model.a, model.off, model.esc.bias]
    else:
        params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    steps = max(1, int(round(G / (bs * T))))
    warm = max(1, min(100, steps // 10))
    lr_at = lambda s: lr * (s + 1) / warm if s < warm else lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    tr = torch.from_numpy(np.ascontiguousarray(train).astype(np.int64))
    g = torch.Generator().manual_seed(seed)
    t0, c0 = time.time(), cpu_seconds()
    first = run = None
    for s in range(steps):
        for gr in opt.param_groups:
            gr["lr"] = lr_at(s)
        ix = torch.randint(0, len(tr) - T - 1, (bs,), generator=g)
        x = torch.stack([tr[i:i + T] for i in ix]); y = torch.stack([tr[i + 1:i + T + 1] for i in ix])
        loss = -f(x, y)[0].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        v = loss.item()
        if s == 0:
            first = run = v
        run = 0.9 * run + 0.1 * v
        if log and (s % 200 == 0 or s == steps - 1):
            log(f"step {s}/{steps} loss {v / LN2:.3f} bits  {time.time() - t0:.0f}s")
    model.eval()
    return {"gradient_tokens": steps * bs * T, "steps": steps, "lr": lr, "which": which, "seed": seed,
            "epochs_over_the_text": steps * bs * T / len(tr), "wall_seconds": time.time() - t0, "cpu_seconds": cpu_seconds() - c0,
            "threads": torch.get_num_threads(), "first_step_train_bits_per_token": first / LN2, "last_train_bits_per_token_ema": run / LN2}
