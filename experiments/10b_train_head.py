"""EXP-10b (worker p10): train a draft head on the target's own hidden states (CPU).

Data: data/p10/<model>/store_* from 10a (features of the target along its own greedy answers to the store
prompts).  The last 300 store prompts of a fixed permutation are held out for model selection; the test
prompts are never read here.

Loss at a target position p (the state the head must predict; its argmax through the frozen output projection
is the token the target emits there):
    w_reg * MSE(standardised predicted state, standardised true state)
  + (1 - soft) * CE(hard label = the target's argmax) + soft * KL(target distribution || head distribution)
with the softmax restricted to a per-batch candidate set: the target's top-`kneg` tokens at every loss position
of the batch plus the `nfreq` most frequent answer tokens (the full 49,152-way softmax would dominate the cost).
Depth 1 uses every answer position (true states in, as in EAGLE-1).  Depths 2..K use `nq` random start
positions per document and feed the head its OWN predicted states with the TRUE tokens: exactly the situation
of a drafted token that still matters (all earlier drafted tokens were accepted).

  python experiments/10b_train_head.py <tag> [key=value ...]
keys: model kind d_model n_heads mlp_hidden feats(final|pen|both) share_in window depth nq epochs bs lr wd
      w_reg soft kneg nfreq max_docs seed threads eval_docs eval_depth detach ridge
      drop_test_twins (default 1: store prompts that are token-identical to a test prompt are not trained on; the
      heads t576, b256, mlp576 and t576all were trained before this option existed, i.e. WITH those 8 prompts)
      sources: "store" (default: the answer positions of the store prompts, ~0.77M positions), or e.g.
               "store_all+store_human" (10a extra splits: also the target's states on the prompt text and on the human
               answers, teacher-forced; labels are always the target's own argmax)
Out: data/p10/<model>/head_<tag>.pt (best held-out checkpoint), results/exp10b_train_<model>_<tag>.json
"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from draft_head import DraftHead, save_head  # noqa: E402

A = dict(model="SmolLM2-135M-Instruct", kind="tf", d_model=576, n_heads=9, mlp_hidden=1536, feats="final", share_in=1,
         window=0, depth=4, nq=32, epochs=6, bs=16, lr=1e-3, wd=0.05, w_reg=1.0, soft=0.5, kneg=8, nfreq=2048,
         max_docs=0, seed=0, threads=4, eval_docs=100, eval_depth=8, detach=1, n_val=300, max_minutes=0.0, ridge=1,
         ridge_lambda=10.0, sources="store", drop_test_twins=1)
tag = sys.argv[1]
for kv in sys.argv[2:]:
    k, v = kv.split("=")
    A[k] = type(A[k])(v) if not isinstance(A[k], str) else v
torch.set_num_threads(A["threads"]); torch.manual_seed(A["seed"])
name = A["model"]
D = os.path.join(ROOT, "data", "p10", name)
EOS = 2


def load_split(split, feats):
    M = dict(np.load(os.path.join(D, f"{split}_meta.npz")))
    Fs = [np.load(os.path.join(D, f"{split}_{f}.f16.npy"), mmap_mode="r") for f in feats]
    return M, Fs


feat_names = {"final": ["final"], "pen": ["pen"], "both": ["final", "pen"]}[A["feats"]]
stat_names = ["final"] + (["pen"] if "pen" in feat_names else [])
true_rows = [stat_names.index(f) for f in feat_names]


class Src:
    """one feature split of 10a.  first_valid: first local position a draft may start from / whose successor is a
    loss target (the answer region for 'store' and 'store_human', everything for 'store_all')."""

    def __init__(self, split, in_ram=True):
        self.split = split
        M = dict(np.load(os.path.join(D, f"{split}_meta.npz")))
        self.M = M
        ld = (lambda f: np.ascontiguousarray(np.load(f, mmap_mode="r"))) if in_ram else (lambda f: np.load(f, mmap_mode="r"))
        self.arr = {f: ld(os.path.join(D, f"{split}_{f}.f16.npy")) for f in set(feat_names + ["final"])}
        self.start, self.npos = M["start"], M["npos"]
        self.first_valid = np.zeros(len(self.npos), np.int64) if split.endswith("_all") else M["prompt_len"] - 1 - M["s0"]
        self.tok_in, self.tok_next, self.amax, self.top_ids = M["tok_in"], M["tok_next"], M["amax"], M["top_ids"]


src_names = A["sources"].split("+")
SRC = [Src(n) for n in src_names]
VAL = SRC[src_names.index("store")] if "store" in src_names else Src("store", in_ram=False)
ndoc = len(VAL.npos)
perm = np.random.default_rng(0).permutation(ndoc)                       # fixed split, shared with the replay
val_ids, train_ids = np.sort(perm[-A["n_val"]:]), np.sort(perm[:-A["n_val"]])
if A["drop_test_twins"]:
    # correction from the parent's audit: a few store prompts are token-identical to test prompts; never train on them
    import gzip
    Gz = json.load(gzip.open(os.path.join(ROOT, "results", f"exp03_gen_{name}.json.gz"), "rt"))
    tk = {tuple(x["prompt"]) for x in Gz["test"]}
    twin_ids = [j for j, x in enumerate(Gz["store"]) if tuple(x["prompt"]) in tk]
    train_ids = np.array([j for j in train_ids if j not in set(twin_ids)])
    print("store prompts identical to a test prompt, removed from training:", len(twin_ids), flush=True)
    del Gz
if A["max_docs"]:                                                       # random subset (the store is ordered by prompt length)
    train_ids = np.sort(np.random.default_rng(100 + A["seed"]).choice(train_ids, A["max_docs"], replace=False))
json.dump({"val_docs": val_ids.tolist(), "n_store_docs": int(ndoc)}, open(os.path.join(D, "heldout_split.json"), "w"))
# a document = (source index, document index); every source lists the store prompts in the same order
train_docs = np.array([(si, j) for si in range(len(SRC)) for j in train_ids if SRC[si].npos[j] - SRC[si].first_valid[j] >= 2])
val_docs = np.array([(-1, j) for j in val_ids])
# the store is ordered by prompt length, so the per-epoch evaluation uses an evenly spaced subset of the held-out prompts
eval_sel = val_docs[np.linspace(0, len(val_docs) - 1, min(A["eval_docs"], len(val_docs))).astype(int)]
doc_len = np.array([SRC[si].npos[j] for si, j in train_docs])

from safetensors.torch import load_file  # noqa: E402
sd = load_file(os.path.join(ROOT, "models", name, "model.safetensors"))
emb = sd["model.embed_tokens.weight"].float()
V, d = emb.shape

# statistics and token frequencies from a sample of the training positions
rs0 = np.random.default_rng(2)
samp = {f: [] for f in stat_names}; freq = np.zeros(V, np.int64); n_train_pos = 0
for si, sc in enumerate(SRC):
    pos = np.concatenate([np.arange(sc.start[j] + sc.first_valid[j], sc.start[j + 1]) for s2, j in train_docs if s2 == si])
    n_train_pos += len(pos)
    sub = np.sort(rs0.choice(pos, min(120000, len(pos)), replace=False))
    for f in stat_names:
        samp[f].append(sc.arr[f][sub].astype(np.float32))
    freq += np.bincount(sc.amax[pos], minlength=V)
mean = np.stack([np.concatenate(samp[f]).mean(0) for f in stat_names])
std = np.stack([np.concatenate(samp[f]).std(0) + 1e-3 for f in stat_names])
del samp
freq_ids = np.argsort(-freq)[:A["nfreq"]]

head = DraftHead(emb, torch.tensor(mean), torch.tensor(std), A["d_model"], A["n_heads"], A["mlp_hidden"], A["kind"],
                 share_in=bool(A["share_in"]), window=A["window"], true_rows=true_rows)
if A["ridge"]:
    # closed-form warm start: ridge regression of the standardised next final state on [true states, token embedding]
    rs = np.random.default_rng(1)
    es = float(head.emb_scale)
    Xs, Xp, Ys = [], [], []
    for si, sc in enumerate(SRC):
        cand_q = np.concatenate([np.arange(sc.start[j] + sc.first_valid[j], sc.start[j + 1] - 1) for s2, j in train_docs if s2 == si])
        qs = np.sort(rs.choice(cand_q, min(150000 // len(SRC), len(cand_q)), replace=False))
        E = emb[torch.from_numpy(sc.tok_next[qs].astype(np.int64))].numpy() * es
        one = np.ones((len(qs), 1), np.float32)
        Xs.append(np.concatenate([(sc.arr[f][qs].astype(np.float32) - mean[r]) / std[r] for f, r in zip(feat_names, true_rows)] + [E, one], 1))
        Xp.append(np.concatenate([(sc.arr["final"][qs].astype(np.float32) - mean[0]) / std[0], E, one], 1))
        Ys.append((sc.arr["final"][qs + 1].astype(np.float32) - mean[0]) / std[0])

    def solve(X, Y):
        X = np.concatenate(X).astype(np.float64); Y = np.concatenate(Y).astype(np.float64)
        return torch.tensor(np.linalg.solve(X.T @ X + A["ridge_lambda"] * np.eye(X.shape[1]), X.T @ Y), dtype=torch.float32)
    head.ridge_init(solve(Xs, Ys), None if head.share_in else solve(Xp, Ys))
    del Xs, Xp, Ys
print(tag, A, "params", head.n_params(), "train docs", len(train_docs), "train positions", n_train_pos, "val docs", len(val_docs), flush=True)
mean0, std0 = head.mean[0], head.std[0]


def make_batch(doc_ids):
    """doc_ids: array of (source, doc).  source -1 = the held-out store documents (answer positions)."""
    B = len(doc_ids)
    scs = [VAL if si < 0 else SRC[si] for si, _ in doc_ids]
    S = int(max(sc.npos[j] for sc, (_, j) in zip(scs, doc_ids)))
    feats = np.zeros((B, S, len(feat_names), d), np.float32)
    tgt = np.zeros((B, S, d), np.float32)
    tn = np.zeros((B, S), np.int64); lab = np.zeros((B, S), np.int64)
    tvalid = np.zeros((B, S), bool); bvalid = np.zeros((B, S), bool); tops = np.zeros((B, S, A["kneg"]), np.int64)
    for r, (sc, (_, j)) in enumerate(zip(scs, doc_ids)):
        a, n = int(sc.start[j]), int(sc.npos[j])
        for c, f in enumerate(feat_names):
            feats[r, :n, c] = sc.arr[f][a:a + n]
        tgt[r, :n] = sc.arr["final"][a:a + n]
        tn[r, :n] = sc.tok_next[a:a + n].clip(0); lab[r, :n] = sc.amax[a:a + n]; tops[r, :n] = sc.top_ids[a:a + n, :A["kneg"]]
        fa = int(sc.first_valid[j])
        tvalid[r, fa + 1:n] = sc.tok_in[a + fa + 1:a + n] != EOS        # target positions (state to predict)
        bvalid[r, fa:n - 1] = True                                      # positions a draft can start from
    return (torch.from_numpy(feats), torch.from_numpy(tgt), torch.from_numpy(tn), torch.from_numpy(lab),
            torch.from_numpy(tvalid), torch.from_numpy(bvalid), tops)


def token_loss(g, tgt_feat, lab_idx, Wc):
    """g [n,d] standardised predictions, tgt_feat [n,d] raw true states, lab_idx [n] index of the label in the candidates"""
    lg = head.raw(g) @ Wc.T
    ls = F.log_softmax(lg, -1)
    hard = F.nll_loss(ls, lab_idx)
    if A["soft"] > 0:
        with torch.no_grad():
            pt = F.softmax(tgt_feat @ Wc.T, -1)
        softl = -(pt * ls).sum(-1).mean()
        return (1 - A["soft"]) * hard + A["soft"] * softl, hard
    return hard, hard


def train_step(doc_ids, rng):
    feats, tgt, tn, lab, tvalid, bvalid, tops = make_batch(doc_ids)
    B, S = tn.shape
    K, nq = A["depth"], A["nq"]
    # random start positions per document for the deeper rollouts
    bases = torch.zeros((B, nq), dtype=torch.long); bok = torch.zeros((B, nq), dtype=torch.bool)
    for r in range(B):
        c = np.nonzero(bvalid[r].numpy())[0]
        if len(c):
            bases[r] = torch.from_numpy(rng.choice(c, nq, replace=len(c) < nq)); bok[r] = True
    g1, G = head.tf_rollout(feats, tn, bases, K, detach=bool(A["detach"]))
    # candidate vocabulary of the batch
    cand = np.union1d(np.unique(tops[tvalid.numpy()]), freq_ids)
    remap = np.full(V, -1, np.int64); remap[cand] = np.arange(len(cand))
    Wc = emb[torch.from_numpy(cand)]
    lab_c = torch.from_numpy(remap[lab.numpy()])
    tstd = (tgt - mean0) / std0
    # depth 1, dense: prediction at q is for target position q + 1
    m1 = tvalid[:, 1:] & bvalid[:, :-1]
    p1 = g1[:, :-1][m1]
    reg = F.mse_loss(p1, tstd[:, 1:][m1])
    tl, hard = token_loss(p1, tgt[:, 1:][m1], lab_c[:, 1:][m1], Wc)
    loss = tl + A["w_reg"] * reg
    stats = {"reg1": float(reg.detach()), "ce1": float(hard.detach()), "cand": len(cand)}
    # depths 2..K at the sampled starts: target position base + j
    for j in range(2, K + 1):
        tp = (bases + j).clamp(max=S - 1)
        mj = bok & ((bases + j) < S) & torch.gather(tvalid, 1, tp)
        if mj.sum() == 0:
            continue
        pj = G[:, :, j - 1][mj]
        idx = tp[mj]; rows = torch.arange(B)[:, None].expand(B, nq)[mj]
        regj = F.mse_loss(pj, tstd[rows, idx])
        tlj, hardj = token_loss(pj, tgt[rows, idx], lab_c[rows, idx], Wc)
        loss = loss + (tlj + A["w_reg"] * regj)
        stats[f"ce{j}"] = float(hardj.detach())
    return loss / K, stats


@torch.no_grad()
def evaluate(doc_ids, depth, bs=10):
    """teacher-forced rollout from every start position; exact argmax over the FULL vocabulary.
    Returns per-depth agreement (unconditional), and the mean chain length (leading correct drafted tokens)."""
    head.eval()
    W = emb
    corr = np.zeros(depth); cnt = np.zeros(depth); lead_sum = 0.0; nbase = 0; mse = 0.0; nm = 0
    for b in range(0, len(doc_ids), bs):
        ids = doc_ids[b:b + bs]
        feats, tgt, tn, lab, tvalid, bvalid, _ = make_batch(ids)
        B, S = tn.shape
        bases = torch.arange(S)[None].expand(B, S)
        _, G = head.tf_rollout(feats, tn, bases, depth, dense=False)
        lead = torch.ones((B, S), dtype=torch.bool)
        L = torch.zeros((B, S))
        for j in range(1, depth + 1):
            tp = (bases + j).clamp(max=S - 1)
            mj = bvalid & ((bases + j) < S) & torch.gather(tvalid, 1, tp)
            pred = (head.raw(G[:, :, j - 1]) @ W.T).argmax(-1)
            ok = (pred == torch.gather(lab, 1, tp)) & mj
            corr[j - 1] += float(ok.sum()); cnt[j - 1] += float(mj.sum())
            lead = lead & ok
            L += lead.float()
            if j == 1:
                tstd = (tgt - mean0) / std0
                mse += float(((G[:, :, 0] - torch.gather(tstd, 1, tp[:, :, None].expand(-1, -1, d))) ** 2).mean(-1)[mj].sum()); nm += int(mj.sum())
        m1 = bvalid & torch.gather(tvalid, 1, (bases + 1).clamp(max=S - 1)) & ((bases + 1) < S)
        lead_sum += float(L[m1].sum()); nbase += int(m1.sum())
    head.train()
    return {"agree_by_depth": (corr / np.maximum(cnt, 1)).tolist(), "n_by_depth": cnt.tolist(),
            "mean_chain_accept": lead_sum / max(nbase, 1), "starts": nbase, "mse_depth1": mse / max(nm, 1)}


opt = torch.optim.AdamW(head.parameters(), lr=A["lr"], weight_decay=A["wd"], betas=(0.9, 0.98))
steps_per_epoch = int(np.ceil(len(train_docs) / A["bs"]))
total = steps_per_epoch * A["epochs"]
warm = min(200, total // 10)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / total))) + 0.0)
rng = np.random.default_rng(A["seed"])
R = {"tag": tag, "args": A, "store_prompts_identical_to_a_test_prompt_removed": int(len(twin_ids)) if A["drop_test_twins"] else 0,
     "params": head.n_params(), "mult_adds": head.mult_adds_per_drafted_token(),
     "train_docs": int(len(train_docs)), "train_positions": int(n_train_pos), "val_docs": int(len(val_docs)),
     "machine": "cloud CPU child container, not target hardware", "log": [], "evals": []}
ev = evaluate(eval_sel, A["eval_depth"])
ev.update(step=0, epoch=0); R["evals"].append(ev)
print("eval step 0", [round(x, 3) for x in ev["agree_by_depth"]], "chain", round(ev["mean_chain_accept"], 3), flush=True)
best = -1.0; step = 0; t0 = time.time(); stop = False
out_pt = os.path.join(D, f"head_{tag}.pt")
head.train()
for ep in range(A["epochs"]):
    order = rng.permutation(len(train_docs))
    # documents of similar length together (less padding), batches in random order
    chunks = [order[i:i + A["bs"] * 20] for i in range(0, len(order), A["bs"] * 20)]
    batches = []
    for c in chunks:
        c = c[np.argsort(doc_len[c], kind="stable")]
        batches += [c[i:i + A["bs"]] for i in range(0, len(c), A["bs"])]
    for bi in rng.permutation(len(batches)):
        loss, st = train_step(train_docs[batches[bi]], rng)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        if step % 50 == 0:
            st.update(step=step, loss=float(loss), seconds=time.time() - t0, lr=sched.get_last_lr()[0])
            R["log"].append(st)
            print(f"ep {ep} step {step}/{total} loss {float(loss):.3f} " + " ".join(f"{k} {v:.3f}" for k, v in st.items() if k.startswith(("ce", "reg"))) +
                  f" cand {st['cand']} {time.time() - t0:.0f}s", flush=True)
        if A["max_minutes"] and (time.time() - t0) > 60 * A["max_minutes"]:
            stop = True; break
    ev = evaluate(eval_sel, A["eval_depth"])
    ev.update(step=step, epoch=ep + 1, train_seconds=time.time() - t0); R["evals"].append(ev)
    print("eval epoch", ep + 1, [round(x, 3) for x in ev["agree_by_depth"]], "chain", round(ev["mean_chain_accept"], 3),
          "mse1", round(ev["mse_depth1"], 3), f"{time.time() - t0:.0f}s", flush=True)
    if ev["mean_chain_accept"] > best:
        best = ev["mean_chain_accept"]
        save_head(head, out_pt, {"tag": tag, "args": A, "feat_names": feat_names, "epoch": ep + 1})
        R["best_epoch"] = ep + 1
    json.dump(R, open(os.path.join(ROOT, "results", f"exp10b_train_{name}_{tag}.json"), "w"), indent=1)
    if stop:
        break
R["train_seconds"] = time.time() - t0
R["stopped_early_by_time_limit"] = stop
json.dump(R, open(os.path.join(ROOT, "results", f"exp10b_train_{name}_{tag}.json"), "w"), indent=1)
print("done", tag, "best held-out mean chain accept", best, "epoch", R.get("best_epoch"))
