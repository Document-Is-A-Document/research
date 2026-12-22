"""EXP-N4a: teacher pass for the soft index and for logit distillation (task n4).

  python experiments/n4a_teacher_pass.py check MODEL [stories=300 threads=4]
      On the first evaluation stories: (1) HF module, 06b convention (no prefix, tokens 2.., full 50,257 softmax);
      (2) own forward pass, same layout, compact vocabulary (must agree up to the dropped mass); (3) production
      layout (EOT NL prefix, SEP/NL mapping, top-K); probe statistics, error of the probe threshold, throughput.
      Out: results/n4_teacher_check_<MODEL>.json
  python experiments/n4a_teacher_pass.py evalset MODEL [threads=1]
      The teacher's bits/byte on the whole evaluation stream in student tokens, with the students' scoring code
      (all stories and the strict subset). Out: results/n4_teacher_evalset_<MODEL>.json, data/n4/eval_teacher<MODEL>.npz
  python experiments/n4a_teacher_pass.py fixfirst MODEL
      Patch the separator rows of the finished segments with the first-token distribution marginalised over leading
      whitespace (segments written before that fix stored P(. | EOT NL)). Out: results/n4_teacher_firsttoken_<MODEL>.json
  python experiments/n4a_teacher_pass.py run MODEL START N [K=32 threads=4 budget=6000 block=512]
      Teacher distributions for the tokens that follow stream positions START .. START+N-1 of the compact train
      stream (START must be 0 or follow a separator). Resumable. Out: data/n4/teach_<MODEL>_<START>_<N>_*.{u16,f16,f32}
      and results/n4_teacher_run_<MODEL>_<START>_<N>.json (throughput, teacher bits/token on those positions).
MODEL: 8M | 28M | ... (roneneldan/TinyStories-<MODEL>).  Timings: cloud CPU child container, not target hardware.
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import n4_common as nc  # noqa: E402
from n4_teacher import load_teacher, EOT, NL  # noqa: E402

MODE, MODEL = sys.argv[1], sys.argv[2]
pos_args = [a for a in sys.argv[3:] if "=" not in a]
A = dict(stories=300, threads=4, K=32, budget=6000, block=512, probe_min=0.01, max_seconds=0)
for kv in sys.argv[3:]:
    if "=" in kv:
        k, v = kv.split("=", 1)
        A[k] = type(A[k])(float(v))
torch.set_num_threads(int(A["threads"]))
te, hf = load_teacher(MODEL, ROOT)
K = int(A["K"])
LN2 = math.log(2)
from tokenizers import Tokenizer  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
_tk = Tokenizer.from_file(hf_hub_download("openai-community/gpt2", "tokenizer.json", local_dir=os.path.join(ROOT, "models", "gpt2-tokenizer")))
# GPT-2 ids of whitespace-only tokens of the compact vocabulary: the student stream holds stripped stories, so the
# distribution after SEP is marginalised over them (n4_teacher.NeoTeacher.first_token_dist)
WS = [int(g) for g in nc.cmap()[2:] if _tk.decode([int(g)]).strip() == ""]


def batches_by_length(lens, budget):
    """indices grouped into batches of similar length with at most `budget` padded positions (each batch >= 1 story)."""
    order = np.argsort(lens, kind="stable")
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * (lens[i] + 3) > budget:
            out.append(cur); cur = []
        cur.append(int(i))
    if cur:
        out.append(cur)
    return out


if MODE == "check":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=os.path.join(ROOT, "models", "hf"))
    st = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))[:int(A["stories"])]
    ids = [np.asarray(tok(s, add_special_tokens=False)["input_ids"], dtype=np.int64) for s in st]
    nbytes = sum(len(s.encode("utf-8")) for s in st)
    lens = [len(x) for x in ids]
    R = {"model": MODEL, "stories": len(st), "tokens": int(sum(lens)), "utf8_bytes": nbytes, "threads": int(A["threads"]),
         "machine": "cloud CPU child container (4 vCPU), not target hardware", "K": K, "probe_min": A["probe_min"]}
    # (1) HF reference, 06b convention
    bits_hf = 0.0; n2 = 0
    with torch.no_grad():
        for b in batches_by_length(lens, 2048):
            ml = max(lens[i] for i in b)
            x = torch.full((len(b), ml), EOT, dtype=torch.long)
            for r, i in enumerate(b):
                x[r, :lens[i]] = torch.from_numpy(ids[i])
            lp = torch.log_softmax(hf(input_ids=x).logits, -1)
            for r, i in enumerate(b):
                bits_hf += float(-lp[r, :lens[i] - 1].gather(1, torch.from_numpy(ids[i][1:])[:, None]).double().sum()) / LN2
                n2 += lens[i] - 1
    R["hf_06b_convention"] = {"tokens_scored": n2, "bits_per_token": bits_hf / n2, "bits_per_byte_excl_first_token": bits_hf / nbytes}
    print("hf", R["hf_06b_convention"], flush=True)
    # (2) own forward, no prefix, compact vocabulary; (3) production layout
    for name, prefix in (("own_no_prefix", False), ("own_production_layout", True)):
        b2 = bsep = 0.0; drop = []; ST = {}
        t0 = time.time()
        for b in batches_by_length(lens, int(A["budget"])):
            out, s_ = te.score_stories([ids[i] for i in b], K=K, probe_min=A["probe_min"], prefix=prefix)
            for k_, v in s_.items():
                ST[k_] = ST.get(k_, 0) + v
            for o in out:
                b2 += float(-np.log(o["p_true"][:-1].astype(np.float64)).sum()) / LN2
                bsep += float(-math.log(float(o["p_true"][-1]))) / LN2
        el = time.time() - t0
        R[name] = {"bits_per_token_tokens_2on": b2 / n2, "bits_per_byte_excl_first_token": b2 / nbytes,
                   "mean_bits_of_SEP_after_story": bsep / len(st), "seconds": el, "student_positions_per_s": sum(lens) / el, **ST}
        print(name, R[name], flush=True)
    first = np.array([int(te.inv[x[0]]) for x in ids])
    R["mean_bits_first_token_given_EOT_NL"] = float(-np.log(te.first_token_dist()[first].double().numpy()).mean() / LN2)
    R["mean_bits_first_token_marginalised_over_leading_whitespace"] = float(-np.log(te.first_token_dist(WS)[first].double().numpy()).mean() / LN2)
    R["whitespace_only_tokens"] = [_tk.decode([g]) for g in WS]
    # dropped mass (GPT-2 tokens outside the compact vocabulary) and exactness of the probe threshold, on 40 stories
    sub = [ids[i] for i in range(min(40, len(ids)))]
    x = torch.full((len(sub), max(len(s) for s in sub) + 3), EOT, dtype=torch.long)
    for r, s in enumerate(sub):
        x[r, 1] = NL; x[r, 2:2 + len(s)] = torch.from_numpy(s); x[r, 2 + len(s)] = NL
    h, _ = te.forward(x)
    dm = torch.cat([te.dropped_mass(h[r, 2:2 + len(s)]) for r, s in enumerate(sub)])
    R["dropped_mass_outside_compact_vocab"] = {"mean": float(dm.mean()), "max": float(dm.max()), "positions": int(len(dm))}
    ex, s0 = te.score_stories(sub, K=K, probe_min=0.0, return_full=True)
    ap, s1 = te.score_stories(sub, K=K, probe_min=A["probe_min"], return_full=True)
    tv = torch.cat([0.5 * (a["full"] - e["full"]).abs().sum(-1) for a, e in zip(ap, ex)])
    R["probe_threshold_error"] = {"positions": int(len(tv)), "mean_total_variation": float(tv.mean()), "max_total_variation": float(tv.max()),
                                  "probes_exact": s0["probes"], "probes_with_threshold": s1["probes"],
                                  "mean_r_weighted_by_pNL": s0["sum_r_pnl"] / max(s0["sum_pnl"], 1e-30),
                                  "mean_pNL_per_position": s0["sum_pnl"] / s0["positions"]}
    # top-K mass
    mass = np.concatenate([o["p"].sum(-1) for o in ap])
    m16 = np.concatenate([o["p"][:, :16].sum(-1) for o in ap])
    R["topK_mass"] = {"K": K, "mean_mass_topK": float(mass.mean()), "mean_mass_top16": float(m16.mean()),
                      "mean_mass_top4": float(np.concatenate([o["p"][:, :4].sum(-1) for o in ap]).mean())}
    print(json.dumps(R, indent=1))
    json.dump(R, open(os.path.join(ROOT, "results", f"n4_teacher_check_{MODEL}.json"), "w"), indent=1)
    sys.exit(0)

if MODE == "evalset":
    # The teacher on the fixed evaluation stream, in student tokens and with the students' scoring code path
    # (n4_common.bits_report): the reference the students are compared with. Nothing is tuned on it.
    ev = nc.load_eval().astype(np.int64)
    cm = nc.cmap().astype(np.int64)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=os.path.join(ROOT, "models", "hf"))
    st = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
    ids = [np.asarray(tok(s_, add_special_tokens=False)["input_ids"], dtype=np.int64) for s_ in st]
    seps = np.flatnonzero(ev == 0)
    assert len(seps) == len(st) + 1 and all(seps[k + 1] - seps[k] - 1 == len(ids[k]) for k in range(len(st)))
    lp = np.zeros(len(ev) - 1); top1 = np.zeros(len(ev) - 1, dtype=bool)
    d0 = te.first_token_dist(WS)
    lens = [len(x) for x in ids]
    t0 = time.time(); n_unk = 0
    for b in batches_by_length(lens, int(A["budget"])):
        out, _ = te.score_stories([ids[i] for i in b], K=K, probe_min=A["probe_min"])
        for i, o in zip(b, out):
            a = int(seps[i])                                 # the separator before story i; lp[j] is for ev[j + 1]
            first_c = int(te.inv[ids[i][0]])
            lp[a] = math.log(max(float(d0[first_c]), 1e-30)); top1[a] = int(d0.argmax()) == first_c
            pt = o["p_true"].astype(np.float64).copy()
            unk = np.flatnonzero(te.inv[ids[i][1:]] == 1)    # targets outside the compact vocabulary: full softmax of the HF module
            if len(unk):
                with torch.no_grad():
                    lg = torch.log_softmax(hf(input_ids=torch.tensor([[EOT, NL] + ids[i].tolist()])).logits[0], -1)
                for u in unk:
                    pt[u] = float(lg[2 + u, ids[i][u + 1]].exp()); n_unk += 1
            lp[a + 1:a + 1 + len(pt)] = np.log(np.maximum(pt, 1e-30))
            top1[a + 1:a + 1 + len(pt)] = o["ids"][:, 0] == ev[a + 2:a + 2 + len(pt)]
    sid, nbytes, flags = nc.eval_story_info()
    R = {"model": MODEL, "machine": "cloud CPU child container (4 vCPU), not target hardware", "seconds": time.time() - t0,
         "layout": "production layout of n4a (EOT NL prefix per story, SEP = NL EOT NL; first token: marginalised over leading "
                   "whitespace); UNK targets scored with the full softmax",
         "unk_targets": n_unk, "eval": nc.bits_report(lp, ev, sid, nbytes, flags)}
    tg, s_ = ev[1:], sid[1:]
    for name, ks in (("all", np.ones(len(nbytes), dtype=bool)), ("strict", flags == 0)):
        R["eval"][name]["top1_acc_content"] = float(top1[ks[s_] & (tg != 0)].mean())
    os.makedirs(nc.D4, exist_ok=True)
    np.savez(os.path.join(nc.D4, f"eval_teacher{MODEL}.npz"), lp=lp.astype(np.float32))
    print(json.dumps(R, indent=1))
    json.dump(R, open(os.path.join(ROOT, "results", f"n4_teacher_evalset_{MODEL}.json"), "w"), indent=1)
    sys.exit(0)

if MODE == "fixfirst":
    # Rewrite the rows at separator positions of every COMPLETE segment with the first-token distribution
    # marginalised over leading whitespace (the first passes stored P(. | EOT NL)). Idempotent.
    import glob
    tr = nc.train_stream()
    d0 = te.first_token_dist(WS)
    d0p, d0i = torch.topk(d0, K)
    d0i_np, d0p_np, d0_np = d0i.numpy().astype(np.uint16), d0p.numpy().astype(np.float16), d0.numpy()
    R = {"model": MODEL, "whitespace_only_tokens": [_tk.decode([g]) for g in WS], "segments": [],
         "top10": [[_tk.decode([int(nc.cmap()[i])]), float(p)] for p, i in zip(d0p[:10], d0i[:10])]}
    for f in sorted(glob.glob(os.path.join(nc.D4, f"teach_{MODEL}_*_meta.json"))):
        start, n = (int(v) for v in os.path.basename(f)[:-len("_meta.json")].split("_")[2:4])
        meta = json.load(open(f))
        if meta.get("done", 0) < n or meta.get("first_token") == "marginalised":
            continue
        OI, OP, OT = nc.open_teacher(MODEL, start, n, K, "r+")
        seg = np.asarray(tr[start:start + n + 1])
        e = np.flatnonzero(seg[:n] == 0)
        old_bits = float(-np.log2(np.maximum(np.asarray(OT)[e].astype(np.float64), 1e-30)).mean())
        OI[e] = d0i_np; OP[e] = d0p_np; OT[e] = d0_np[seg[e + 1]]
        OI.flush(); OP.flush(); OT.flush()
        new_bits = float(-np.log2(np.maximum(d0_np[seg[e + 1]].astype(np.float64), 1e-30)).mean())
        meta["first_token"] = "marginalised"
        json.dump(meta, open(f, "w"))
        R["segments"].append({"start": start, "n": n, "separator_rows": int(len(e)), "bits_first_token_before": old_bits, "bits_first_token_after": new_bits})
        print(R["segments"][-1], flush=True)
    out = os.path.join(ROOT, "results", f"n4_teacher_firsttoken_{MODEL}.json")
    if os.path.exists(out):
        R["segments"] = json.load(open(out)).get("segments", []) + R["segments"]
    json.dump(R, open(out, "w"), indent=1)
    print(R["top10"])
    sys.exit(0)

# ---- run ----------------------------------------------------------------------------------------------------
START, N = int(float(pos_args[0])), int(float(pos_args[1]))
tr = nc.train_stream()
cm = nc.cmap().astype(np.int64)
assert START == 0 or tr[START - 1] == 0, "START must be 0 or follow a separator"
assert START + N < len(tr)
OI, OP, OT = nc.open_teacher(MODEL, START, N, K, "r+" if os.path.exists(nc.teacher_paths(MODEL, START, N)[3]) else "w+")
meta_path = nc.teacher_paths(MODEL, START, N)[3]
meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {"done": 0, "seconds": 0.0, "bits_sum": 0.0, "bits_sum_sep": 0.0,
                                                                     "n_sep": 0, "probes": 0, "free_exact": 0, "K": K}
d0 = te.first_token_dist(WS)
meta["first_token"] = "marginalised"
d0p, d0i = torch.topk(d0, K)
d0i_np, d0p_np, d0_np = d0i.numpy().astype(np.uint16), d0p.numpy().astype(np.float16), d0.numpy()
# stories that begin inside [START, START+N): boundaries from the separators (read a margin past the end for the last story)
seg = np.asarray(tr[START:min(len(tr), START + N + 4096)])
seps = np.flatnonzero(seg == 0)
starts = np.r_[0, seps[:-1] + 1]
keep = starts < N
starts, ends = starts[keep], seps[keep]                    # story k = seg[starts[k] : ends[k]], separator at ends[k]
assert len(starts) and ends[-1] >= N - 1, "margin too small for the last story"
MAXT = hf.config.max_position_embeddings - 3              # longer stories are scored on their first MAXT tokens only
meta.setdefault("truncated_positions", 0)
first_story = int(np.searchsorted(starts, meta["done"]))
print(MODEL, "positions", N, "stories", len(starts), "resuming at story", first_story, flush=True)
t0 = time.time(); last_save = t0
BL = int(A["block"])
for s0 in range(first_story, len(starts), BL):
    blk = range(s0, min(len(starts), s0 + BL))
    gp = [cm[seg[starts[k]:min(ends[k], starts[k] + MAXT)].astype(np.int64)] for k in blk]
    lens = [len(g) for g in gp]
    for b in batches_by_length(lens, int(A["budget"])):
        out, st_ = te.score_stories([gp[i] for i in b], K=K, probe_min=A["probe_min"])
        meta["probes"] += st_["probes"]; meta["free_exact"] += st_["free_exact"]
        for i, o in zip(b, out):
            k = blk[i]
            a, e = int(starts[k]), int(ends[k])            # positions a .. e-1 are the story tokens, e the separator
            hi = min(e, N, a + MAXT)
            if min(e, N) > hi:                              # beyond the teacher's context: no teacher mass stored
                OI[hi:min(e, N)] = 0; OP[hi:min(e, N)] = 0; OT[hi:min(e, N)] = 0
                meta["truncated_positions"] += min(e, N) - hi
            if hi > a:
                OI[a:hi] = o["ids"][:hi - a]; OP[a:hi] = o["p"][:hi - a].astype(np.float16); OT[a:hi] = o["p_true"][:hi - a]
                meta["bits_sum"] += float(-np.log(np.maximum(o["p_true"][:hi - a].astype(np.float64), 1e-30)).sum()) / LN2
            if e < N:                                       # the separator position: first-token distribution
                OI[e] = d0i_np; OP[e] = d0p_np
                nx = int(seg[e + 1]) if e + 1 < len(seg) else 0
                OT[e] = d0_np[nx]
                meta["bits_sum_sep"] += -math.log(max(float(d0_np[nx]), 1e-30)) / LN2; meta["n_sep"] += 1
    done = min(N, int(ends[blk[-1]]) + 1)
    now = time.time()
    meta["done"] = done; meta["seconds"] += now - last_save; last_save = now
    if (s0 // BL) % 20 == 0 or done >= N:
        OI.flush(); OP.flush(); OT.flush()
        json.dump(meta, open(meta_path, "w"))
        print(f"{done} / {N} positions, {meta['seconds']:.0f} s, {done / max(meta['seconds'], 1e-9):.0f} pos/s", flush=True)
    if A["max_seconds"] and now - t0 > A["max_seconds"]:
        break
OI.flush(); OP.flush(); OT.flush()
json.dump(meta, open(meta_path, "w"))
n_story_tok = meta["done"] - meta["n_sep"] - meta["truncated_positions"]
R = {"model": MODEL, "start": START, "positions_requested": N, "positions_done": meta["done"], "K": K, "probe_min": A["probe_min"],
     "threads": int(A["threads"]), "seconds": meta["seconds"], "positions_per_s": meta["done"] / max(meta["seconds"], 1e-9),
     "machine": "cloud CPU child container (4 vCPU), not target hardware",
     "teacher_bits_per_token_story_positions": meta["bits_sum"] / max(n_story_tok, 1),
     "teacher_bits_per_token_after_separator": meta["bits_sum_sep"] / max(meta["n_sep"], 1),
     "note": "story positions: next token is a story token or the closing separator (mapped NL EOT); 'after separator': the "
             "first token of the next story given EOT NL",
     "probes": meta["probes"], "free_exact_r": meta["free_exact"], "truncated_positions_without_teacher": meta["truncated_positions"]}
print(json.dumps(R, indent=1))
json.dump(R, open(os.path.join(ROOT, "results", f"n4_teacher_run_{MODEL}_{START}_{N}.json"), "w"), indent=1)
