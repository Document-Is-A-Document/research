"""n7c: single-thread greedy decoding speed of the context-mixing head next to the two-level models trained in the
same container, all in ONE process with the configurations interleaved round by round (shared cloud machines vary by
10-25% between runs, so only same-session numbers are compared).

  OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python experiments/n7c_cm_timing.py OUT "machine label" rounds=7 \
        cm=NAME1,NAME2,... two=n7_esc64_prior_L0,n7_esc64_prior_d64L1,n7_esc64_prior_L1 [bit=NAME,... data=wt103]
Protocol of EXP-05/05b/05e: greedy, 200 prompts of 16 test tokens, 112 new tokens each; per round every configuration
decodes all 200 prompts; best and median over the rounds. Two-level models: implementations/tiny_infer_fast.py
(exact greedy and head-only). Context-mixing models: implementations/cm_infer.py (exact greedy and head-only).
Bitwise context-mixing models (form B, bit=): implementations/cm_bit_fast.py (exact greedy by best-first search, and
descent = the more probable branch at every node, approximate), cm_bit.py (reference decoder), replay of real text.
Checks stored in the output: the compiled context-mixing decoder against the PyTorch reference model on every
generated token of the first `check` prompts; the fast two-level engine against the reference engine likewise.
Out: results/n7_timing_<OUT>.json. Timings are of the machine it ran on (cloud CPU, not target hardware).
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import cm_data  # noqa: E402
import cm_index as ci  # noqa: E402
import cm_head as ch  # noqa: E402
import cm_train as cmt  # noqa: E402
import cm_infer as cinf  # noqa: E402
import cm_infer_fast as cfast  # noqa: E402
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402

import psutil  # noqa: E402


def rss(tag):
    print("memory after", tag, "%.2f GB" % (psutil.Process().memory_info().rss / 1e9), flush=True)


OUT, machine = sys.argv[1], sys.argv[2]
A = dict(rounds=7, cm="", bit="", two="n7_esc64_prior_L0,n7_esc64_prior_d64L1,n7_esc64_prior_L1", data="wt103", check=20, index_frac=0.8,
         n_index=2e8, nseq=200)
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
torch.set_num_threads(1)
PROMPT, NEW, NSEQ, ROUNDS, CHECK = 16, 112, int(A["nseq"]), int(A["rounds"]), int(A["check"])
D = cm_data.load(A["data"], index_frac=float(A["index_frac"]), n_index=int(A["n_index"]), n_grad=0, need_index=False)
V = D["V"]
ename = "test" if A["data"] == "wt103" else "eval"
test = D["evals"][ename]
starts = np.random.default_rng(0).integers(0, len(test) - 200, NSEQ)
prompts = [np.ascontiguousarray(test[s:s + PROMPT]) for s in starts]
seqs = [np.ascontiguousarray(test[s:s + PROMPT + NEW]) for s in starts]
R = {"machine": machine, "threads": 1, "prompt_tokens": PROMPT, "new_tokens": NEW, "sequences": NSEQ, "rounds": ROUNDS, "args": A,
     "configs": {}, "checks": {}}
configs = []                                                  # (label, callable(prompt) -> tokens[, extra])

# ---- two-level models (their order-4 successor index, cached)
two = [n for n in A["two"].split(",") if n]
if two:
    if A["data"] == "wt103":
        cache = os.path.join(ROOT, "data", f"idx_cache_bpe8k_{float(A['index_frac']):g}.npz")
        if os.path.exists(cache):
            z = np.load(cache)
            IDX = [z[f"a{i}"] for i in range(len(z.files))]
        else:
            from escape_lm import build_index
            train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"), mmap_mode="r")
            IDX = build_index(np.ascontiguousarray(train[:D["n_index"]]), V)
            np.savez(cache, **{f"a{i}": a for i, a in enumerate(IDX)})
        res = lambda n: os.path.join(ROOT, "results", f"exp04g_{n}.json")
        ck = lambda n: os.path.join(ROOT, "data", "ckpt", f"{n}.pt")
    else:
        import tinystories_common as tc
        IDX = tc.cached_index(D["n_index"], V)
        res = lambda n: os.path.join(ROOT, "results", f"exp06_ts_{n}.json")
        ck = lambda n: os.path.join(ROOT, "data", "ckpt", f"ts_{n}.pt")
    R["two_level_index_bytes"] = int(sum(a.nbytes for a in IDX))
    rss("two-level index")
    E = tf.prepare_index_escape(*IDX)
    for n in two:
        meta = json.load(open(res(n)))
        m = int(meta["args"]["m"])
        Wt, heads, ew, eb, a, off = ti.load_escape(torch.load(ck(n), map_location="cpu"))
        FW = tf.prepare(Wt); SC = tf.prepare_screen(FW[0])
        tf.generate_escape_fast(prompts[0], 4, m, 0, *FW, heads, ew, eb, a, off, *E, *SC)
        ti.generate_escape(prompts[0], 4, m, 0, *Wt, heads, ew, eb, a, off, *IDX)
        same = True
        for p in prompts[:CHECK]:
            for mode in (0, 2):
                x = tf.generate_escape_fast(p, NEW, m, mode, *FW, heads, ew, eb, a, off, *E, *SC)[0]
                y = ti.generate_escape(p, NEW, m, mode, *Wt, heads, ew, eb, a, off, *IDX)[0]
                same = same and bool((x == y).all())
        t = meta.get("test", meta.get("eval", {}))
        R["checks"][n] = {"fast_engine_equals_reference_engine": same}
        info = {"kind": "two-level", "d": int(meta["args"]["d"]), "L": int(meta["args"]["L"]), "m": m, "core_params": meta.get("core_params"),
                "bits_per_token": t.get("bits_per_token", t.get("bits_per_token_all"))}
        for mode, label in ((0, "exact_greedy"), (2, "head_only")):
            f = (lambda p, FW=FW, heads=heads, ew=ew, eb=eb, a=a, off=off, SC=SC, m=m, mode=mode:
                 tf.generate_escape_fast(p, NEW, m, mode, *FW, heads, ew, eb, a, off, *E, *SC))
            configs.append((f"{n}|{label}", f, dict(info, mode=label)))

# ---- context-mixing models
cms = [n for n in A["cm"].split(",") if n]
loaded = {}
for n in cms:
    meta = json.load(open(os.path.join(ROOT, "results", f"n7_cm_{n}.json")))
    a = meta["args"]
    key = int(a["N"])
    if key not in loaded:                                                    # one private copy of the index per order
        idx = ci.load_cm_index(cm_data.index_dir(D["tag"], key))
        rss("context-mixing index")
        loaded[key] = (idx, cfast.prepare_fast_index(ch.Features(idx, ch.make_cfg(m=int(a["m"]), N=key))))
        rss("packed context tables")
    idx, FI = loaded[key]
    skip = None
    if int(a["skip"]):
        if "skip" not in loaded:
            import cm_skip
            loaded["skip"] = cm_skip.load_skip(cm_skip.skip_dir(D["tag"]))
        skip = loaded["skip"]
    z = np.load(os.path.join(ROOT, "data", "ckpt", f"n7_cm_{n}.npz"))
    W = {k: z[k] for k in cmt.WKEYS}; fl = z["fl"]; cfg = z["cfg"]
    feat = ch.Features(idx, cfg, skip)
    WT = cmt.to_decoder(W, fl)
    args = feat.args() + (feat.top, feat.topq) + WT
    FX = cfast.prepare_fast(feat, W, FI)
    fargs = feat.args() + (feat.top, feat.topq, fl) + FX
    cinf.cm_generate(prompts[0], 4, 0, *args); cfast.cm_generate_fast(prompts[0], 4, 0, *fargs)
    model = ch.from_arrays(W, fl, V, int(a["m"]), int(a["N"]), int(a["h2bits"]), int(a["h3bits"]), bool(int(a["cache"])), bool(int(a["skip"])))
    bad = badh = tot = 0
    for p in prompts[:CHECK]:                                  # reference decoder against the PyTorch reference model
        toks = cinf.cm_generate(p, NEW, 0, *args)[0]
        head = cinf.cm_generate(p, NEW, 2, *args)[0]
        bad += ch.reference_check(model, feat, idx, toks, PROMPT); badh += ch.reference_check(model, feat, idx, head, PROMPT, head_only=True)
        tot += NEW
    same = True
    for p in prompts:                                          # fast decoder against the reference decoder, every prompt
        for mode in (0, 2):
            x = cinf.cm_generate(p, NEW, mode, *args); y = cfast.cm_generate_fast(p, NEW, mode, *fargs)
            same = same and bool((x[0] == y[0]).all()) and x[1] == y[1] and x[2] == y[2]
    del model
    rss("model " + n)
    R["checks"][n] = {"generated_tokens_checked_against_pytorch": tot, "exact_greedy_tokens_not_equal_to_pytorch_reference": bad,
                      "head_only_tokens_not_equal_to_pytorch_reference": badh,
                      "fast_decoder_identical_to_reference_decoder_on_all_prompts": same}
    t = meta.get("test", meta.get("eval", {}))
    info = {"kind": "context mixing", "m": int(a["m"]), "N": int(a["N"]), "cache": int(a["cache"]), "skip": int(a["skip"]),
            "bits_per_token": t.get("bits_per_token"), "index_bytes": meta["index_bytes"], "skip_lists_bytes": meta.get("skip_lists_bytes", 0),
            "fast_decoder_extra_context_table_bytes": cfast.fast_bytes(FX), "mixer_params": meta["mixer_params"]}
    for mode, label in ((0, "exact_greedy"), (2, "head_only")):
        f = lambda p, fargs=fargs, mode=mode: cfast.cm_generate_fast(p, NEW, mode, *fargs)
        configs.append((f"{n}|{label}", f, dict(info, mode=label, engine="cm_infer_fast")))
    f = lambda p, args=args: cinf.cm_generate(p, NEW, 0, *args)
    configs.append((f"{n}|exact_greedy_reference_decoder", f, dict(info, mode="exact_greedy", engine="cm_infer")))
    # replay of the real test text (each of the 112 tokens predicted from the true history): the cost on real text
    f = lambda q, fargs=fargs: cfast.cm_generate_fast(q, NEW, 4, *fargs)
    configs.append((f"{n}|replay_real_text_exact", f, dict(info, mode="replay", engine="cm_infer_fast", _inputs=seqs)))

# ---- bitwise context-mixing models (form B)
bits = [n for n in A["bit"].split(",") if n]
if bits:
    import cm_bit as cb  # noqa: E402
    import cm_bit_fast as cbf  # noqa: E402
bit_lists = {}
for n in bits:
    meta = json.load(open(os.path.join(ROOT, "results", f"n7_bit_{n}.json")))
    a = meta["args"]
    key = int(a["N"])
    if key in loaded:
        idx = loaded[key][0]
    else:                                                      # only the context tables are needed: private copies of those
        if ("ctx", key) not in loaded:
            idx = ci.load_cm_index(cm_data.index_dir(D["tag"], key), mmap=True)
            for lv in idx["levels"].values():
                for k_ in ("keys", "meta", "dr"):
                    lv[k_] = np.array(lv[k_])
            loaded[("ctx", key)] = idx
            rss("context tables")
        idx = loaded[("ctx", key)]
    suffix = "" if a["code"] == "id" else "_" + a["code"]
    if (key, suffix) not in bit_lists:
        bit_lists[(key, suffix)] = cb.load_bit_index(os.path.join(ROOT, "data", f"cm_bit_{D['tag']}_N{key}{suffix}"), concat=True)
        rss("token-sorted lists")
    M = cb.BitModel(idx, bit_lists[(key, suffix)], cache=int(a["cache"]), use=tuple(u for u in a["use"].split(",") if u),
                    lam=(float(a["lam0"]), float(a["lam1"]), float(a["lam2"])), CB=int(a.get("cb", 6)), CD=int(a.get("cd", 6)))
    M.Wt[:] = np.load(os.path.join(ROOT, "data", "ckpt", f"n7_bit_{n}.npz"))["Wt"]
    wsb = cbf.workspace(M, max_len=PROMPT + NEW + 8)
    fxb = cbf.prepare_fast(M)

    def fastb(p, mode, M=M, wsb=wsb, fxb=fxb):
        o, st = cbf.generate_fast(M, fxb, wsb, p, NEW, mode)
        return o, int(st[0]), int(st[3])

    def refb(p, mode, M=M):
        o, st = M.generate(p, NEW, mode)
        return o, int(st[0]), 0

    fastb(prompts[0], 0); fastb(prompts[0], 1); refb(prompts[0], 0); refb(prompts[0], 1); fastb(seqs[0], 4)
    bad = tot = 0
    for p in prompts[:CHECK]:                                  # reference decoder against the dense PyTorch reference
        bad += cb.reference_check(M, refb(p, 0)[0], PROMPT)
        tot += NEW
    same = True
    for p in prompts:                                          # fast decoder against the reference decoder, every prompt
        for mode in (0, 1):
            same = same and bool((fastb(p, mode)[0] == refb(p, mode)[0]).all())
    rss("model " + n)
    R["checks"][n] = {"generated_tokens_checked_against_pytorch": tot, "exact_greedy_tokens_not_equal_to_pytorch_reference": bad,
                      "fast_decoder_identical_to_reference_decoder_on_all_prompts": same}
    t = meta.get("test", meta.get("eval", {}))
    info = {"kind": "context mixing", "form": "B (bitwise over a code tree)", "N": key, "cache": int(a["cache"]),
            "bits_per_token": t.get("bits_per_token"), "index_bytes": meta["bit_lists_bytes"] + meta["context_tables_bytes"],
            "fast_decoder_extra_table_bytes": cbf.fast_bytes(fxb), "mixer_params": meta["mixer_params"]}
    configs.append((f"{n}|exact_greedy", lambda p, f=fastb: f(p, 0), dict(info, mode="exact_greedy", engine="cm_bit_fast")))
    configs.append((f"{n}|descent", lambda p, f=fastb: f(p, 1), dict(info, mode="descent", engine="cm_bit_fast")))
    configs.append((f"{n}|exact_greedy_reference_decoder", lambda p, f=refb: f(p, 0), dict(info, mode="exact_greedy", engine="cm_bit")))
    configs.append((f"{n}|replay_real_text_exact", lambda q, f=fastb: f(q, 4), dict(info, mode="replay", engine="cm_bit_fast", _inputs=seqs)))
print("checks", R["checks"], flush=True)

# ---- interleaved timing
times = {c[0]: [] for c in configs}
extra = {}
for r in range(ROUNDS):
    for label, f, info in configs:
        t0 = time.perf_counter()
        outs = [f(p) for p in info.get("_inputs", prompts)]
        times[label].append(time.perf_counter() - t0)
        if r == 0:
            extra[label] = (sum(int(o[1]) for o in outs) / (NSEQ * NEW), [o[0] for o in outs], sum(int(o[2]) for o in outs if np.ndim(o[2]) == 0) / (NSEQ * NEW))
    print("round", r, {k: round(NSEQ * NEW / v[-1]) for k, v in times.items()}, flush=True)
for label, f, info in configs:
    ts = times[label]
    row = dict({k_: v_ for k_, v_ in info.items() if not k_.startswith("_")}, tok_per_s_best=NSEQ * NEW / min(ts), tok_per_s_median=NSEQ * NEW / float(np.median(ts)),
               us_per_token_best=1e6 * min(ts) / (NSEQ * NEW), seconds_all_rounds=ts,
               tail_evaluations_or_comparisons_per_new_token=extra[label][0])
    name, mode = label.split("|")
    row["tok_per_s_all_rounds"] = [NSEQ * NEW / x for x in ts]
    if mode.startswith("replay"):
        row["replay_top1_accuracy"] = extra[label][2]
    if info.get("form"):
        row["search_nodes_per_new_token"] = extra[label][0]
    if mode in ("head_only", "descent"):
        ex = extra[f"{name}|exact_greedy"][1]
        row["sequences_identical_to_exact_greedy"] = float(np.mean([(x == y).all() for x, y in zip(extra[label][1], ex)]))
    R["configs"][label] = row
json.dump(R, open(os.path.join(ROOT, "results", f"n7_timing_{OUT}.json"), "w"), indent=1)
for k, v in R["configs"].items():
    print(k, round(v["tok_per_s_best"]), round(v["tok_per_s_median"]), v.get("bits_per_token"), flush=True)
