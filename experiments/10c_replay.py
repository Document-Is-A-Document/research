"""EXP-10c (worker p10): raw material for the offline replay of head drafts and index drafts.

For every answer position of the chosen documents this script records, along the target's exact greedy output y:
  index side (per position tau, true context prompt + y[:tau]):
     the 03b drafts (16 tokens) of the context store and of the suffix store of the model's own answers, with
     match order / number of matches / agreement
  head side (per start t >= 1 and draft depth j = 1..K; the head starts from the TRUE state that produced
     y[t-1], is fed the true tokens y[t-1], y[t], ... and its own predicted states):
     rank of y[t+j-1] under the head (full 49,152-token argmax), its logit, the head's top-32 tokens and logits,
     log-sum-exp, and the head's logits of the two index candidates for that position.
A drafted token only matters while all earlier drafted tokens were accepted, so these teacher-forced rollouts
determine exactly what any chain or tree draft of the head would have had accepted (see 10d_policies.py).

  python experiments/10c_replay.py <head tag> <split: test|val> [model] [depth] [free-running chains: 1|0]
split val = the 300 held-out store prompts (suffix store built WITHOUT them); test = the 300 test prompts.

De-duplication (correction from the parent session's audit, verified here): 7 of the 300 test prompts of the 135M
file (6 of the 360M file) have a token-identical prompt in the store, with the identical answer.  The suffix store
used for the head-side material and the default index drafts therefore EXCLUDES every store entry whose prompt
equals a prompt of the evaluated split (test: 8 store entries; val: the training-part entries equal to a held-out
prompt), and `has_twin` marks the evaluated prompts that had such an entry (10d reports on the others).  The drafts
of the original, full store (M15's protocol) are kept beside as stF_* so that M15 can still be reproduced.
A tag of the form <head>@sl<N> restricts the head's own choices to the N most frequent answer tokens of the store
plus the tokens of the prompt (the cheap output stage of 10g); the true token's logit and the index candidates'
logits stay exact, as in the real loop.
Out: data/p10/<model>/replay_<tag>_<split>.npz ; results/exp10c_replay_<model>_<tag>_<split>.json (summary)
"""
import gzip, json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from suffix_store import SuffixStore, ContextStore  # noqa: E402
from draft_head import load_head  # noqa: E402

tag = sys.argv[1]
split = sys.argv[2] if len(sys.argv) > 2 else "test"
name = sys.argv[3] if len(sys.argv) > 3 else "SmolLM2-135M-Instruct"
K = int(sys.argv[4]) if len(sys.argv) > 4 else 16
FREE = int(sys.argv[5]) if len(sys.argv) > 5 else 1       # also record the free-running chains (needed for confidence cuts)
TOPB, KI = 32, 16
D = os.path.join(ROOT, "data", "p10", name)
G = json.load(gzip.open(os.path.join(ROOT, "results", f"exp03_gen_{name}.json.gz"), "rt"))
SEP, TAIL, MAX_N = G["vocab"] + 7, 16, 16
t00 = time.time()

from safetensors.torch import load_file  # noqa: E402
emb = load_file(os.path.join(ROOT, "models", name, "model.safetensors"))["model.embed_tokens.weight"].float()
head = ck = None
SL = int(tag.split("@sl")[1]) if "@sl" in tag else 0        # tag "<head>@sl4096": cheap output stage, see below
if tag != "none":
    head, ck = load_head(os.path.join(D, f"head_{tag.split('@')[0]}.pt"), emb)
    feat_names = ck["extra"]["feat_names"]

hold = json.load(open(os.path.join(D, "heldout_split.json")))
val_docs = hold["val_docs"]
pkey = lambda dd: tuple(dd["prompt"])
if split == "test":
    docs = G["test"]; doc_ids = list(range(len(docs))); store_full = G["store"]; fsplit = "test"
else:
    vs = set(val_docs)
    docs = [G["store"][j] for j in val_docs]; doc_ids = list(val_docs); fsplit = "store"
    store_full = [d for j, d in enumerate(G["store"]) if j not in vs]
eval_keys = {pkey(d) for d in docs}
full_keys = {pkey(d) for d in store_full}
store_docs = [d for d in store_full if pkey(d) not in eval_keys]          # de-duplicated store
has_twin = np.array([pkey(d) in full_keys for d in docs])


def build_store(dl):
    sq = []
    for dd in dl:
        sq += dd["prompt"][-TAIL:] + dd["gen"] + [SEP]
    return SuffixStore(np.asarray(sq, dtype=np.int64), SEP, max_n=MAX_N), len(sq)


S_self, n_seq = build_store(store_docs)
S_full, n_seq_full = build_store(store_full)
seq = [0] * n_seq
print(tag, split, "docs", len(docs), "with an identical prompt in the store:", int(has_twin.sum()), "store docs", len(store_docs), "of", len(store_full),
      "store tokens", n_seq, "of", n_seq_full, flush=True)

Ts = np.array([len(d["gen"]) for d in docs]); off = np.concatenate([[0], np.cumsum(Ts)]); NT = int(off[-1])
y = np.concatenate([np.asarray(d["gen"], np.int32) for d in docs])
ctx_n = np.zeros(NT, np.int16); ctx_draft = np.full((NT, KI), -1, np.int32)
st_n = np.zeros(NT, np.int16); st_cnt = np.zeros(NT, np.int32); st_agree = np.zeros(NT, np.float32)
st_draft = np.full((NT, KI), -1, np.int32)
stF_n = np.zeros(NT, np.int16); stF_draft = np.full((NT, KI), -1, np.int32)      # original full store (M15 protocol)
t0 = time.time()
for di, d in enumerate(docs):
    p, g = d["prompt"], d["gen"]
    full = list(p) + list(g)
    cs = ContextStore(max_n=MAX_N, min_n=2); cs.extend(p)
    for t in range(len(g)):
        a = off[di] + t
        dr, n = cs.draft(KI)
        ctx_n[a] = n if len(dr) else 0; ctx_draft[a, :len(dr)] = dr
        dr, n, c, ag = S_self.draft(full[max(0, len(p) + t - MAX_N):len(p) + t], KI)
        st_n[a] = n if len(dr) else 0; st_cnt[a] = c; st_agree[a] = ag; st_draft[a, :len(dr)] = dr
        dr, n, c, ag = S_full.draft(full[max(0, len(p) + t - MAX_N):len(p) + t], KI)
        stF_n[a] = n if len(dr) else 0; stF_draft[a, :len(dr)] = dr
        cs.extend([g[t]])
print("index drafts", round(time.time() - t0), "s", flush=True)
out = dict(off=off, y=y, ctx_n=ctx_n, ctx_draft=ctx_draft, st_n=st_n, st_cnt=st_cnt, st_agree=st_agree, st_draft=st_draft,
           stF_n=stF_n, stF_draft=stF_draft, has_twin=has_twin,
           doc_ids=np.asarray(doc_ids), prompt_len=np.array([len(d["prompt"]) for d in docs]))
summ = {"tag": tag, "split": split, "model": name, "docs": len(docs), "answer_tokens": NT, "store_tokens": n_seq,
        "store_tokens_full": n_seq_full, "store_docs": len(store_docs), "store_docs_full": len(store_full),
        "prompts_with_identical_store_prompt": int(has_twin.sum()),
        "note": "agreement summaries below are over ALL prompts of the split; 10d reports on the prompts without an identical store prompt",
        "depth": K, "index_seconds": time.time() - t0}

if head is not None:
    M = dict(np.load(os.path.join(D, f"{fsplit}_meta.npz")))
    Fs = [np.load(os.path.join(D, f"{fsplit}_{f}.f16.npy"), mmap_mode="r") for f in feat_names]
    start, npos = M["start"], M["npos"]
    first_ans = M["prompt_len"] - 1 - M["s0"]
    rank = np.full((NT, K), 30000, np.int16); l_true = np.zeros((NT, K), np.float32); lse = np.zeros((NT, K), np.float32)
    top_id = np.zeros((NT, K, TOPB), np.int32); top_l = np.zeros((NT, K, TOPB), np.float32)
    l_ctx = np.full((NT, K), -1e9, np.float32); l_st = np.full((NT, K), -1e9, np.float32)
    c_ctx = np.where(ctx_n > 0, ctx_draft[:, 0], -1); c_st = np.where(st_n > 0, st_draft[:, 0], -1)
    chain_tok = np.full((NT, K), -1, np.int32); chain_p = np.zeros((NT, K), np.float32)   # the head's real (free-running) chain
    order = np.argsort([npos[j] for j in doc_ids], kind="stable")
    t0 = time.time(); bs = 8
    W = emb
    V = emb.shape[0]
    if SL:
        fq = np.zeros(V, np.int64)
        for dd in store_docs:
            np.add.at(fq, dd["gen"], 1)
        base_allow = torch.zeros(V, dtype=torch.bool); base_allow[torch.from_numpy(np.argsort(-fq)[:SL].copy())] = True
    with torch.no_grad():
        for b in range(0, len(order), bs):
            sel = order[b:b + bs]
            js = [doc_ids[i] for i in sel]
            B, S = len(js), int(max(npos[j] for j in js))
            feats = np.zeros((B, S, len(Fs), emb.shape[1]), np.float32); tn = np.zeros((B, S), np.int64)
            for r, j in enumerate(js):
                a, n = int(start[j]), int(npos[j])
                for c, f in enumerate(Fs):
                    feats[r, :n, c] = f[a:a + n]
                tn[r, :n] = M["tok_next"][a:a + n].clip(0)
            bases = torch.arange(S)[None].expand(B, S)
            allow = None
            if SL:
                allow = base_allow[None].repeat(B, 1)
                for r, i in enumerate(sel):
                    allow[r, torch.tensor(docs[i]["prompt"])] = True
            _, Gh = head.tf_rollout(torch.from_numpy(feats), torch.from_numpy(tn), bases, K, dense=False)
            for j in range(1, K + 1):
                lg = head.raw(Gh[:, :, j - 1]) @ W.T                       # [B,S,V] exact logits
                lgm = lg if allow is None else lg.masked_fill(~allow[:, None, :], float("-inf"))
                tv, ti = torch.topk(lgm, TOPB, dim=-1)
                ls = torch.logsumexp(lgm, -1)
                for r, i in enumerate(sel):
                    T = int(Ts[i]); fa = int(first_ans[doc_ids[i]])
                    if T - j < 1:
                        continue
                    # starts t = 1 .. T-j  (target tau = t + j - 1 <= T-1); base local index = fa + t - 1
                    ts = np.arange(1, T - j + 1)
                    bl = torch.from_numpy(fa + ts - 1)
                    tau = off[i] + ts + j - 1
                    rows = off[i] + ts
                    lr = lg[r, bl]                                         # [n,V]
                    yt = torch.from_numpy(y[tau].astype(np.int64))
                    lt = lr.gather(1, yt[:, None])[:, 0]
                    rk_ = (lgm[r, bl] > lt[:, None]).sum(-1).clamp(max=30000)
                    if allow is not None:
                        rk_ = torch.where(allow[r, yt], rk_, torch.full_like(rk_, 30000))
                    rank[rows, j - 1] = rk_.numpy()
                    l_true[rows, j - 1] = lt.numpy(); lse[rows, j - 1] = ls[r, bl].numpy()
                    top_id[rows, j - 1] = ti[r, bl].numpy(); top_l[rows, j - 1] = tv[r, bl].numpy()
                    cc = torch.from_numpy(c_ctx[tau].astype(np.int64)); m = cc >= 0
                    l_ctx[rows[m.numpy()], j - 1] = lr[m].gather(1, cc[m][:, None])[:, 0].numpy()
                    cc = torch.from_numpy(c_st[tau].astype(np.int64)); m = cc >= 0
                    l_st[rows[m.numpy()], j - 1] = lr[m].gather(1, cc[m][:, None])[:, 0].numpy()
            # free-running chains (the head fed its own tokens): exact draft tokens and confidences
            if FREE:
                _, _, ftok, fpr = head.tf_rollout(torch.from_numpy(feats), torch.from_numpy(tn), bases, K, dense=False, free=True, allow=allow)
            for r, i in enumerate(sel):
                T = int(Ts[i]); fa = int(first_ans[doc_ids[i]])
                if T < 2 or not FREE:
                    continue
                ts = np.arange(1, T)
                chain_tok[off[i] + ts] = ftok[r, fa + ts - 1].numpy(); chain_p[off[i] + ts] = fpr[r, fa + ts - 1].numpy()
            if (b // bs) % 5 == 0:
                print(f"rollouts {b}/{len(order)} docs {time.time() - t0:.0f}s", flush=True)
    out.update(rank=rank, l_true=l_true, lse=lse, top_id=top_id, top_l=top_l, l_ctx=l_ctx, l_st=l_st)
    if FREE:
        out.update(chain_tok=chain_tok, chain_p=chain_p)
    # quick summary: agreement by depth (unconditional and conditional on all earlier drafted tokens being right)
    valid = np.zeros((NT, K), bool)
    for i in range(len(docs)):
        T = int(Ts[i])
        for j in range(1, K + 1):
            if T - j >= 1:
                valid[off[i] + 1:off[i] + T - j + 1, j - 1] = True
    ok = (rank == 0) & valid
    lead = np.cumprod(ok, axis=1).astype(bool)
    prev = np.concatenate([np.ones((NT, 1), bool), lead[:, :-1]], 1) & valid
    summ.update(rollout_seconds=time.time() - t0,
                agree_by_depth=[float(ok[:, j].sum() / max(valid[:, j].sum(), 1)) for j in range(K)],
                agree_by_depth_given_earlier_right=[float(lead[:, j].sum() / max(prev[:, j].sum(), 1)) for j in range(K)],
                n_by_depth=[int(valid[:, j].sum()) for j in range(K)],
                n_given_earlier_right=[int(prev[:, j].sum()) for j in range(K)],
                top8_recall_by_depth=[float(((rank < 8) & valid)[:, j].sum() / max(valid[:, j].sum(), 1)) for j in range(K)],
                mean_leading_correct_all_starts=float(lead.sum(1)[valid[:, 0]].mean()))
    print("agree by depth", [round(x, 3) for x in summ["agree_by_depth"]], flush=True)
    print("given earlier right", [round(x, 3) for x in summ["agree_by_depth_given_earlier_right"]], flush=True)
np.savez(os.path.join(D, f"replay_{tag}_{split}.npz"), **out)
summ["seconds"] = time.time() - t00
json.dump(summ, open(os.path.join(ROOT, "results", f"exp10c_replay_{name}_{tag}_{split}.json"), "w"), indent=1)
print("done", round(summ["seconds"]), "s")
