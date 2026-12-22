"""EXP-N3 (worker n3): the two-level shortlist head of EXP-04g with a second, keyed candidate source.

c of the m head slots are filled from successor lists filed under a context key, the others from the literal n-gram
index; every candidate also gets three features per keyed level (implementations/keyed_index.py, escape_keyed_lm.py).
The key is either a product-quantised code of a frozen network's state (neural key) or a hash of a skip-gram /
word-class pattern (non-neural control); the lists of a source are built by experiments/n3_lists.py.
The model stays a proper distribution (head over candidates + ESC, tail over the rest): bits/token compare with 04g/04h.

  python experiments/n3_train.py NAME src=SRCID c=16 R=64 d=128 L=2 m=64 prior=1 tokens=2e7 index_frac=0.8 seed=0 machine=...
     src    source id (or 'ID1+ID2'); '' = no keyed source (the 04g model)
     c, R   slots reserved for keyed candidates; rows read per keyed list
     minc, minshare  a keyed row becomes a candidate only with count >= minc and share >= minshare (default: always)
     untie=1         separate output embeddings (trainable when the core is frozen: "freeze the model, retrain the head")
     feats=0         keyed candidates without the keyed features (their weights stay 0)
     aux=<ckpt>      "two cores, no extra index" control: the candidates' logits of a frozen second network (a dense
                     04e checkpoint), centred over the candidates, are added with one learned scale
     init=<ckpt>  start from a checkpoint (04g / n3 checkpoint, or a dense 04e checkpoint: then only the core and the
                  embeddings are loaded); freeze_core=1 trains only the head scalars and the ESC unit on top of the
                  frozen core and embeddings (the one-core, zero-extra-multiply-add variant); with a frozen core a
                  scale tau on the network's own candidate logits can be trained too (tau=1; default 0 = fixed at 1)
  ... mode=coverage cs=0,8,16,32,64   model-free: shortlist coverage on validation and on a slice of gradient text
  ... eval_ckpt=n3_<NAME>.pt         re-evaluate a saved checkpoint
     splits=valid,test,gtail   which sets the final evaluation covers (pilot runs use splits=valid: nothing is chosen on test)
Out: results/n3_<NAME>.json, data/ckpt/n3_<NAME>.pt, per-position log-probabilities in data/n3/lp/<NAME>_<split>.npz.
Every evaluation is reported on all scored tokens and on the tokens outside / inside the verbatim-overlap spans
(>= 32 tokens that occur verbatim in train; experiments/n3_overlap_report.py).
SMALL SCALE, CPU-trained. Quality numbers are hardware-independent; training speed is of the machine it ran on.
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from escape_lm import batch_shortlists  # noqa: E402
from escape_keyed_lm import KeyedHead  # noqa: E402
from keyed_index import NXF, batch_keyed_shortlists  # noqa: E402
from n3_common import (DN3, GRAD_FROM, eval_batches, load_ckpt, load_head_state, load_literal_index, load_source, load_tokens,  # noqa: E402
                       overlap_masks, tok_info)

NAME = sys.argv[1]
A = dict(d=128, L=2, m=64, prior=1, mem_in=0, tokens=2e7, seed=0, lr=3e-3, bs=64, T=128, index_frac=0.8, machine="unlabelled",
         src="", c=16, R=64, minc=1, minshare=0.0, feats=1, aux="", tau=0, untie=0, init="", freeze_core=0, mode="train", eval_ckpt="", cs="0,4,8,16,24,32,64", limit=0, off4=-3.0, splits="valid,test,gtail")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
d, L, T, BS, M_ = int(A["d"]), int(A["L"]), int(A["T"]), int(A["bs"]), int(A["m"])
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
info = tok_info()
V = info["vocab"]
train, valid, test = load_tokens()
n_index = int(len(train) * float(A["index_frac"]))
n_grad = int(len(train) * GRAD_FROM)
assert n_grad >= n_index, "gradient data must not overlap the index"
t0 = time.time()
IDX = load_literal_index(A["index_frac"])
keyfn, XL, metas = load_source(A["src"], A["index_frac"])
for mt in metas:
    assert mt["index_tokens"] == n_index, "keyed lists were built for another index size"
index_bytes = sum(a.nbytes for a in IDX)
keyed_bytes = sum(a.nbytes for a in XL) if XL is not None else 0
gtail = train[len(train) - 400000:]                       # gradient-split text (the key model and the head train on it)
train = train[n_grad:]
print("index", round(time.time() - t0), "s", round(index_bytes / 1e9, 2), "GB literal,", round(keyed_bytes / 1e9, 2), "GB keyed", flush=True)

aux = None
if A["aux"]:                                               # frozen second network whose candidate logits are an extra feature
    from neural_key import KeyModel
    aux = KeyModel(load_ckpt(A["aux"]), V, T).lm
torch.manual_seed(int(A["seed"]))      # building a key model / aux network above consumes random numbers; start the model from the seed
model = KeyedHead(V, d, L, T, M_, IDX, XL, keyfn, c=int(A["c"]) if A["src"] else 0, R=int(A["R"]), mem_in=int(A["mem_in"]), aux=aux,
                  prior=bool(int(A["prior"])), off4_init=float(A["off4"]), min_count=int(A["minc"]), min_share=float(A["minshare"]), feats=bool(int(A["feats"])),
                  learn_tau=bool(int(A["freeze_core"])) and bool(int(A["tau"])), untie=bool(int(A["untie"])))


def subset_stats(c, mask):
    n = float(mask.sum())
    f = lambda k: float((c[k] * mask).sum() / max(n, 1.0))
    return {"tokens": int(n), "bits_per_token": float(-(c["lp"] * mask).sum() / max(n, 1.0) / math.log(2)),
            "true_token_in_shortlist": f("in"), "top1_acc_exact_greedy": f("exact_ok"), "true_token_in_04g_shortlist": f("in_base")}


@torch.no_grad()
def evaluate(arr, limit=0, sname="", dump=False):
    model.eval()
    acc = {k: [] for k in ("lp", "in", "pesc", "head_ok", "exact_ok", "need", "in_x", "in_base", "nx")}
    for x, y, sls in eval_batches(arr, 128, T, limit):
        lp, in_sl, pesc, ht, et, need, cand, src = model.logp(x, y)
        in_x = ((cand == y[..., None]) & (src > 0)).any(-1)
        in_base = (torch.from_numpy(batch_shortlists(x.numpy(), M_, V, *IDX)[0]) == y[..., None]).any(-1)
        nx = (src > 0).sum(-1).float()
        for i, sl in enumerate(sls):
            acc["lp"].append(lp[i, sl].double()); acc["in"].append(in_sl[i, sl].double()); acc["pesc"].append(pesc[i, sl].double())
            acc["head_ok"].append((ht[i, sl] == y[i, sl]).double()); acc["exact_ok"].append((et[i, sl] == y[i, sl]).double())
            acc["need"].append(need[i, sl].double())
            acc["in_x"].append(in_x[i, sl].double()); acc["in_base"].append(in_base[i, sl].double()); acc["nx"].append(nx[i, sl].double())
    model.train()
    c = {k: torch.cat(v) for k, v in acc.items()}
    n = len(c["lp"])
    bits = float(-c["lp"].mean() / math.log(2))
    r = {"bits_per_token": bits, "perplexity": 2 ** bits, "tokens_scored": int(n),
         "true_token_in_shortlist": float(c["in"].mean()), "mean_p_escape": float(c["pesc"].mean()),
         "top1_acc_exact_greedy": float(c["exact_ok"].mean()), "top1_acc_head_only_greedy": float(c["head_ok"].mean()),
         "frac_positions_greedy_needs_tail": float(c["need"].mean()),
         "true_token_in_keyed_slot": float(c["in_x"].mean()), "true_token_in_index_only_shortlist_04g": float(c["in_base"].mean()),
         "mean_keyed_slots_used": float(c["nx"].mean()),
         "bits_where_true_in_keyed_slot": float(-(c["lp"] * c["in_x"]).sum() / max(1.0, float(c["in_x"].sum())) / math.log(2)),
         "bits_where_true_in_shortlist": float(-(c["lp"] * c["in"]).sum() / max(1.0, float(c["in"].sum())) / math.log(2)),
         "bits_where_true_not_in_shortlist": float(-(c["lp"] * (1 - c["in"])).sum() / max(1.0, float((1 - c["in"]).sum())) / math.log(2)),
         "bits_where_true_in_04g_shortlist": float(-(c["lp"] * c["in_base"]).sum() / max(1.0, float(c["in_base"].sum())) / math.log(2)),
         "bits_where_true_not_in_04g_shortlist": float(-(c["lp"] * (1 - c["in_base"])).sum() / max(1.0, float((1 - c["in_base"]).sum())) / math.log(2))}
    if sname in ("test", "valid") and not limit:
        ov = torch.from_numpy(overlap_masks(32)[sname]).double()
        assert len(ov) == n
        idx = torch.arange(n)
        r["outside_overlap32"] = subset_stats(c, 1 - ov); r["inside_overlap32"] = subset_stats(c, ov)
        r["first_half"] = subset_stats(c, (idx < n // 2).double()); r["second_half"] = subset_stats(c, (idx >= n // 2).double())
        if dump:
            os.makedirs(os.path.join(DN3, "lp"), exist_ok=True)
            np.savez_compressed(os.path.join(DN3, "lp", f"{NAME}_{sname}.npz"), lp=c["lp"].numpy().astype(np.float32),
                                in_sl=c["in"].numpy() > 0, in_x=c["in_x"].numpy() > 0, exact_ok=c["exact_ok"].numpy() > 0,
                                need=c["need"].numpy() > 0, in_base=c["in_base"].numpy() > 0)
    return r


if A["mode"] == "coverage":      # model-free: is the true next token among the m candidates?
    rows = []
    cs = [int(v) for v in A["cs"].split(",")]
    for sname, arr in (("valid", valid), ("gradient_text_last_400k", gtail)):
        hits = {c_: [] for c_ in cs}; hx = {c_: [] for c_ in cs}; nxs = {c_: [] for c_ in cs}
        for x, y, sls in eval_batches(arr, 128, T, int(A["limit"])):
            qk = model.keys(x)
            for c_ in cs:
                cand, feat, lev, src, xf = batch_keyed_shortlists(x.numpy(), qk, M_, c_ if A["src"] else 0, int(A["R"]), V, *IDX, *model.XL, model.min_lc, model.min_ls)
                hit = cand == y.numpy()[..., None]
                for i, sl in enumerate(sls):
                    hits[c_].append(hit[i, sl].any(-1)); hx[c_].append((hit & (src > 0))[i, sl].any(-1)); nxs[c_].append((src > 0)[i, sl].sum(-1))
        for c_ in cs:
            h = np.concatenate(hits[c_])
            row = {"split": sname, "src": A["src"], "c": c_, "R": int(A["R"]), "minc": int(A["minc"]), "minshare": float(A["minshare"]), "m": M_, "index_frac": float(A["index_frac"]), "tokens_scored": int(h.size),
                   "true_token_in_shortlist": float(h.mean()), "true_token_in_keyed_slot": float(np.concatenate(hx[c_]).mean()),
                   "mean_keyed_slots_used": float(np.concatenate(nxs[c_]).mean())}
            if sname == "valid" and not int(A["limit"]):
                ov = overlap_masks(32)["valid"]
                row["true_token_in_shortlist_outside_overlap32"] = float(h[~ov].mean())
            rows.append(row); print(row, flush=True)
    logf = os.path.join(ROOT, "results", "n3_coverage.json")
    log = json.load(open(logf)) if os.path.exists(logf) else {"what": "shortlist coverage (true next token among the m candidates), windows of 128, stride 64, second half scored; model-free", "runs": {}}
    log["runs"][NAME] = {"args": A, "sources": metas, "seconds": time.time() - t0, "rows": rows}
    json.dump(log, open(logf, "w"), indent=1)
    sys.exit(0)

if A["init"]:
    sd = load_ckpt(A["init"])
    if not any(k.startswith("lm.") for k in sd):       # a dense 04e checkpoint (core + embeddings only): the head starts fresh
        sd = {"lm." + k: v for k, v in sd.items()}
    own = model.state_dict()
    for k, v in sd.items():
        if k == "off" and v.shape[0] == 4:
            own["off"][:4] = v
        elif k in own and own[k].shape == v.shape:
            own[k] = v
        elif k not in ("wc", "soff", "wx", "g", "tau", "out"):
            raise ValueError(f"cannot initialise {k}")
    model.load_state_dict(own)
    if int(A["untie"]) and "out" not in sd:           # the retrainable output embeddings start from the tied ones
        model.tie_output_to_input()
if int(A["freeze_core"]):
    for p in model.lm.parameters():
        p.requires_grad_(False)
sparse = [p for n, p in model.named_parameters() if ".min." in n]
dense = [p for n, p in model.named_parameters() if ".min." not in n and p.requires_grad]
opt = torch.optim.AdamW(dense, lr=A["lr"], betas=(0.9, 0.98), weight_decay=0.01)
opt_s = torch.optim.SparseAdam(sparse, lr=A["lr"]) if sparse else None
steps = int(A["tokens"] / (BS * T)); warm = min(500, steps // 10)
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
train_t = torch.from_numpy(train.astype(np.int64))
out_path = os.path.join(ROOT, "results", f"n3_{NAME}.json")
bpt = {"test": info["splits"]["test"]["bytes_per_token"], "valid": info["splits"]["validation"]["bytes_per_token"]}


def final_eval(R):
    want = A["splits"].split(",")                     # pilot runs pass splits=valid so that nothing is chosen on test
    for sname, arr in (("valid", valid), ("test", test)):
        if sname not in want:
            continue
        r = evaluate(arr, 0, sname, dump=True)
        r["bits_per_byte"] = r["bits_per_token"] / bpt[sname]
        # expected output-layer cost per token under exact greedy decoding, in multiply-adds
        r["expected_output_madds_exact_greedy"] = (M_ + 1) * d + r["frac_positions_greedy_needs_tail"] * V * d
        r["expected_output_madds_sampling"] = (M_ + 1) * d + r["mean_p_escape"] * V * d
        r["full_softmax_madds"] = V * d
        R[sname] = r
        print(sname, r, flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
    if "gtail" in want:
        R["gradient_text_last_400k"] = evaluate(gtail, 0, "gtail")     # text the gradient training saw (overfit / leak check)
        print("gradient_text_last_400k", R["gradient_text_last_400k"], flush=True)
    json.dump(R, open(out_path, "w"), indent=1)


def scalars(R):
    R["prior_scale_a"] = float(model.a.item()); R["prior_offsets_by_context_order_0_to_3"] = model.off.tolist()[:4]
    R["offset_not_literal_candidate"] = float(model.off[4].item())
    R["aux_logit_scale_g"] = float(model.g.item())
    R["own_logit_scale_tau"] = float(model.tau.item())
    R["keyed_feature_weights_per_level_found_logshare_log1pcount"] = [model.wx.tolist()[NXF * l:NXF * l + NXF] for l in range(model.n_lev)]


if A["eval_ckpt"]:               # evaluate a saved checkpoint (no training)
    load_head_state(model, A["eval_ckpt"])
    R = json.load(open(out_path)) if os.path.exists(out_path) else {"name": NAME, "args": A, "note": "evaluation of a checkpoint trained by another script"}
    R["evaluated_checkpoint"] = A["eval_ckpt"]
    scalars(R)
    final_eval(R)
    sys.exit(0)

n_core = sum(p.numel() for n, p in model.named_parameters() if ".blocks." in n or ".nf." in n)
R = {"name": NAME, "args": A, "vocab": V, "core_params": int(n_core), "trainable_params": int(sum(p.numel() for p in dense)),
     "shortlist_index_bytes": int(index_bytes), "keyed_lists_bytes": int(keyed_bytes), "index_tokens": int(n_index),
     "gradient_train_tokens_available": int(len(train)), "steps": steps, "threads": torch.get_num_threads(),
     "flops_per_token_core": int(2 * L * 12 * d * d), "flops_per_token_full_softmax": int(2 * V * d),
     "flops_per_token_head": int(2 * (M_ + 1) * d), "curve": [], "sources": metas, "keyed_slots_c": int(model.c), "keyed_rows_R": int(A["R"]),
     "keyed_levels": int(model.n_lev), "new_scalar_params_trained": 1 + (NXF * model.n_lev if int(A["feats"]) else 0)}
print(NAME, "core", n_core, "steps", steps, "trainable", R["trainable_params"], flush=True)
t0 = time.time(); g = torch.Generator().manual_seed(int(A["seed"])); run = 0.0
for s in range(steps):
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s)
    if opt_s:
        for gr in opt_s.param_groups:
            gr["lr"] = lr_at(s)
    ix = torch.randint(0, len(train_t) - T - 1, (BS,), generator=g)
    x = torch.stack([train_t[i:i + T] for i in ix]); y = torch.stack([train_t[i + 1:i + T + 1] for i in ix])
    loss = -model.logp(x, y)[0].mean()
    if s == 0:
        R["step0_train_bits"] = loss.item() / math.log(2)
    opt.zero_grad(set_to_none=True)
    if opt_s:
        opt_s.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(dense, 1.0)
    opt.step()
    if opt_s:
        opt_s.step()
    run = loss.item() if s == 0 else 0.98 * run + 0.02 * loss.item()
    if s % 500 == 0 or s == steps - 1:
        el = time.time() - t0
        row = {"step": s, "tokens": (s + 1) * BS * T, "train_bits": run / math.log(2), "seconds": el}
        if s % 2500 == 0 or s == steps - 1:
            row["valid_bits"] = evaluate(valid, 40000)["bits_per_token"]
        R["curve"].append(row)
        print(row, f"{(s + 1) * BS * T / max(el, 1e-9):.0f} tok/s", flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
R["train_seconds"] = time.time() - t0
R["machine"] = A["machine"]
os.makedirs(os.path.join(ROOT, "data", "ckpt"), exist_ok=True)
torch.save(model.state_dict(), os.path.join(ROOT, "data", "ckpt", f"n3_{NAME}.pt"))
scalars(R)
final_eval(R)
