"""EXP-q2d (worker q2): single-stream CPU decoding speed of the EXP-q2c models, ALL vocabularies in ONE session,
configurations interleaved round by round (protocol of experiments/06e_tinystories_cpu_inference.py).

  python experiments/q2d_decode.py OUT RUN1,RUN2,... [rounds=3 nseq=50 new=100 prompt=16 fast=1 ram=0 machine=...]
In : results/expq2_run_<RUN>.json, data/ckpt/q2_<RUN>.pt     Out: results/expq2_decode_<OUT>.json
Every model: greedy, KV cache, 1 thread, `new` tokens after a `prompt`-token prompt (the separator and the first
prompt-1 tokens of an evaluation story IN THAT MODEL'S TOKENISATION), the same stories for every model: the first
`nseq` evaluation stories with >= 40 reference tokens that hold at least prompt-1 tokens in every tokenisation timed.
A model with T < prompt + new positions generates T - prompt tokens.
Configurations
  count-tail model : exact       bigvocab.generate_tail_n mode 0 (exact greedy; no vocabulary-sized product)
                     head_only   same engine, tail never consulted (approximation)
                     exact_fast  bigvocab.generate_tail_fast_n mode 0 (core step of tiny_infer_fast, w8) [fast=1]
  neural-tail model: exact       tiny_infer.generate_escape tail_mode 0 (V x d product when P(ESC) > best candidate)
                     head_only   tail_mode 2
  class-tail model : exact       class_tail.generate_class_tail mode 0 (C x d when needed + S x d per opened class)
                     head_only   mode 2
bytes/s = UTF-8 bytes of the generated tokens / seconds (token byte lengths; identical to decoding the text).
Count-tail models: the engine's tokens are checked against the PyTorch model's exact greedy token along every
generated sequence. Indexes are memory-mapped (shared page cache) unless ram=1; one untimed pass warms them.
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import bigvocab as bv  # noqa: E402
import q2_common as qc  # noqa: E402
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
import class_tail as ct  # noqa: E402
import math  # noqa: E402

OUT, RUNS = sys.argv[1], sys.argv[2].split(",")
A = dict(rounds=3, nseq=50, new=100, prompt=16, fast=1, ram=0, machine="unlabelled")
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
torch.set_num_threads(1)
PROMPT, NSEQ = int(A["prompt"]), int(A["nseq"])

# ---- the stories: chosen once, the same for every tokenisation -------------------------------------------------------
ref_ev = qc.stream("w8k", "eval").astype(np.int64)
ref_sep = qc.meta("w8k")["sep_id"]
rs = np.flatnonzero(ref_ev == ref_sep)
ok = (np.diff(rs) >= 40)                                               # story k: >= 40 tokens incl. its leading separator (as 06e)
M = {}
for run in RUNS:
    meta = json.load(open(os.path.join(ROOT, "results", f"expq2_run_{run}.json")))
    tok = meta["args"]["tok"]
    ev = qc.stream(tok, "eval").astype(np.int64)
    seps = np.flatnonzero(ev == qc.meta(tok)["sep_id"])
    assert len(seps) == len(rs)
    ok &= (np.diff(seps) >= PROMPT)                                    # separator + (prompt - 1) story tokens
    M[run] = dict(meta=meta, tok=tok, ev=ev, seps=seps)
stories = np.flatnonzero(ok)[:NSEQ]
assert len(stories) == NSEQ
dupf = os.path.join(ROOT, "results", "expq2_eval_duplicates.json")     # which evaluation stories are verbatim copies of index text
DUP = np.array(json.load(open(dupf))["copy_of_index_text_story"]) if os.path.exists(dupf) else None
R = {"out": OUT, "machine": A["machine"], "threads": 1, "args": A, "stories": [int(s) for s in stories], "runs": {}}

cfgs = []                                                              # (run, config name, function(prompt) -> (toks, a, b))
for run in RUNS:
    m_ = M[run]; a_ = m_["meta"]["args"]
    tok, T, mm, order, count = m_["tok"], int(a_["T"]), int(a_["m"]), int(a_["order"]), a_["tail"] == "count"
    new = min(int(A["new"]), T - PROMPT)
    state = torch.load(os.path.join(ROOT, "data", "ckpt", f"q2_{run}.pt"), map_location="cpu")
    cls = a_["tail"] == "class"
    if cls:
        W, heads, ew, eb, a, off, cw, cb = ct.load_class_tail(state)
    else:
        W, heads, ew, eb, a, off = ti.load_escape(state)
    IDX = bv.load_index(qc.index_dir(tok, order), mmap=not int(A["ram"]))
    TAB = bv.load_tail(qc.tail_dir(tok, int(a_.get("tailK", 129))), mmap=not int(A["ram"])) if count else None
    toklen = qc.toklen(tok).astype(np.int64)
    prompts = [np.ascontiguousarray(m_["ev"][m_["seps"][k]:m_["seps"][k] + PROMPT]) for k in stories]
    m_.update(new=new, toklen=toklen, prompts=prompts, state=state, IDX=IDX, TAB=TAB, count=count, cls=cls, T=T, m=mm, order=order,
              prompt_bytes=int(sum(toklen[p].sum() for p in prompts)))
    if cls:                                                            # class-factored neural tail: (toks, [class products, classes opened, tail tokens])
        NC = int(a_.get("C", 0)) or 1 << int(math.ceil(math.log2(math.sqrt(m_["meta"]["vocab"]))))
        classes = ct.make_classes(np.bincount(qc.stream(tok, "index", mmap=True), minlength=m_["meta"]["vocab"]), NC)
        m_["classes"] = classes

        def mk(mode, W=W, heads=heads, ew=ew, eb=eb, a=a, off=off, IDX=IDX, cw=cw, cb=cb, co=classes[0], mem=classes[2], mm=mm, new=new):
            def f(p):
                toks, st = ct.generate_class_tail(p, new, mm, mode, *W, heads, ew, eb, a, off, *IDX, cw, cb, co, mem)
                return toks, int(st[0]), int(st[2]), int(st[1])
            return f
        cfgs.append((run, "exact", mk(0))); cfgs.append((run, "head_only", mk(2)))
    elif count:
        cfgs.append((run, "exact", lambda p, W=W, heads=heads, ew=ew, eb=eb, a=a, off=off, IDX=IDX, TAB=TAB, mm=mm, new=new:
                     bv.generate_tail_n(p, new, mm, 0, *W, heads, ew, eb, a, off, *IDX, *TAB) + (0,)))
        cfgs.append((run, "head_only", lambda p, W=W, heads=heads, ew=ew, eb=eb, a=a, off=off, IDX=IDX, TAB=TAB, mm=mm, new=new:
                     bv.generate_tail_n(p, new, mm, 2, *W, heads, ew, eb, a, off, *IDX, *TAB) + (0,)))
        if int(A["fast"]):
            FW = tf.prepare(W)
            cfgs.append((run, "exact_fast", lambda p, FW=FW, heads=heads, ew=ew, eb=eb, a=a, off=off, IDX=IDX, TAB=TAB, mm=mm, new=new:
                         bv.generate_tail_fast_n(p, new, mm, 0, *FW, heads, ew, eb, a, off, *IDX, *TAB) + (0,)))
    else:
        I11 = bv.as_ref_layout(IDX)
        for cname, mode in (("exact", 0), ("head_only", 2)):
            cfgs.append((run, cname, lambda p, W=W, heads=heads, ew=ew, eb=eb, a=a, off=off, I11=I11, mm=mm, new=new, mode=mode:
                         ti.generate_escape(p, new, mm, mode, *W, heads, ew, eb, a, off, *I11) + (0, 0)))
print("compiling / warming", len(cfgs), "configurations", flush=True)
for run, cname, fn in cfgs:                                            # compile, and touch every index page that will be used
    for p in M[run]["prompts"]:
        fn(p)
times, outs = {}, {}
for rnd in range(int(A["rounds"])):                                    # interleaved: drift of the machine hits all alike
    for run, cname, fn in cfgs:
        ps = M[run]["prompts"]
        t0 = time.perf_counter()
        res = [fn(p) for p in ps]
        times.setdefault((run, cname), []).append(time.perf_counter() - t0)
        outs[(run, cname)] = res
    print("round", rnd, {f"{r}/{c}": round(v[-1], 3) for (r, c), v in times.items()}, flush=True)

for run in RUNS:
    m_ = M[run]; meta = m_["meta"]; a_ = meta["args"]
    d, L = int(a_["d"]), int(a_["L"])
    E = meta["eval"]
    ntok = NSEQ * m_["new"]
    rr = {"tok": m_["tok"], "vocab": meta["vocab"], "tail": a_["tail"], "m": m_["m"], "order": m_["order"], "T": m_["T"], "d": d, "L": L,
          "prompt_tokens": PROMPT, "new_tokens": m_["new"], "sequences": NSEQ, "prompt_bytes_mean": m_["prompt_bytes"] / NSEQ,
          "eval_bits_per_byte_content": E["bits_per_byte_content"], "eval_bytes_per_content_token": E["bytes_per_content_token"],
          "index_bytes": meta["shortlist_index_bytes"], "configs": {}}
    for cname in ("exact", "head_only", "exact_fast"):
        if (run, cname) not in times:
            continue
        ts, res = times[(run, cname)], outs[(run, cname)]
        best = min(ts)
        nb = int(sum(m_["toklen"][r[0][PROMPT:]].sum() for r in res))
        rr["configs"][cname] = {"seconds_all_rounds": ts, "seconds_best": best, "new_tokens_per_s": ntok / best,
                                "generated_utf8_bytes": nb, "generated_bytes_per_s": nb / best, "generated_bytes_per_token": nb / ntok,
                                "new_tokens_per_s_median_round": ntok / float(np.median(ts)), "generated_bytes_per_s_median_round": nb / float(np.median(ts)),
                                "tail_consultations_per_new_token": sum(int(r[1]) for r in res) / ntok,
                                "tail_tokens_emitted_per_new_token": sum(int(r[2]) for r in res) / ntok if (m_["count"] or m_["cls"]) else None,
                                "classes_opened_per_new_token": sum(int(r[3]) for r in res) / ntok if m_["cls"] else None}
    ex = outs[(run, "exact")]
    if DUP is not None:                                                # generated bytes per token by kind of prompt story
        for nm, sel in (("prompts_from_copied_stories", DUP[stories]), ("prompts_from_other_stories", ~DUP[stories])):
            if sel.any():
                rr["generated_bytes_per_token_" + nm] = float(sum(m_["toklen"][r[0][PROMPT:]].sum() for r, k in zip(ex, sel) if k) / (int(sel.sum()) * m_["new"]))
        rr["prompts_from_copied_stories"] = int(DUP[stories].sum())
    rr["head_only_sequences_identical_to_exact"] = float(np.mean([(x[0] == y[0]).all() for x, y in zip(outs[(run, "head_only")], ex)]))
    if (run, "exact_fast") in outs:
        rr["fast_core_sequences_identical_to_reference_core"] = float(np.mean([(x[0] == y[0]).all() for x, y in zip(outs[(run, "exact_fast")], ex)]))
    # multiply-adds per generated token (KV cache, attention over the cache ignored as elsewhere in the repository)
    madds = L * 12 * d * d + (m_["m"] + 1) * d
    if m_["cls"]:                                                      # C x d when the class probabilities are needed, S x d per opened class
        nc, sc = m_["classes"][2].shape
        madds += (rr["configs"]["exact"]["tail_consultations_per_new_token"] * nc + rr["configs"]["exact"]["classes_opened_per_new_token"] * sc) * d
        rr["classes"], rr["class_size"] = int(nc), int(sc)
    elif not m_["count"]:
        madds += rr["configs"]["exact"]["tail_consultations_per_new_token"] * meta["vocab"] * d
    rr["madds_per_new_token_exact"] = madds
    rr["madds_per_generated_byte_exact"] = madds / rr["configs"]["exact"]["generated_bytes_per_token"]
    rr["madds_per_byte_at_eval_bytes_per_token"] = madds / E["bytes_per_content_token"]
    if m_["count"]:                                                    # the engine must emit the PyTorch model's exact greedy tokens
        model = bv.TailHeadN(meta["vocab"], d, L, m_["T"], m_["m"], m_["IDX"], m_["TAB"]).eval()
        model.load_state_dict(m_["state"])
        seqs = torch.from_numpy(np.stack([r[0] for r in ex]))
        with torch.no_grad():
            r = model.logp(seqs, torch.zeros_like(seqs))
        agree = (r["exact_tok"][:, PROMPT - 1:-1] == seqs[:, PROMPT:])
        rr["engine_tokens_equal_pytorch_exact_greedy"] = float(agree.float().mean())
        rr["engine_tokens_checked"] = int(agree.numel())
        del model
    if m_["cls"]:                                                      # against the brute-force argmax of the full mixture
        model = ct.ClassTailHead(meta["vocab"], d, L, m_["T"], m_["m"], m_["IDX"], m_["classes"]).eval()
        model.load_state_dict(m_["state"])
        seqs = torch.from_numpy(np.stack([r[0] for r in ex]))
        g_ = model.greedy(seqs)
        agree = (g_["exact_tok"][:, PROMPT - 1:-1] == seqs[:, PROMPT:])
        rr["engine_tokens_equal_pytorch_exact_greedy"] = float(agree.float().mean())
        rr["engine_tokens_checked"] = int(agree.numel())
        del model
    if m_["count"]:                                                    # what the tables cost per token, without the core
        seqs_ = [np.ascontiguousarray(r[0]) for r in ex]
        emb_ = np.ascontiguousarray(m_["state"]["lm.emb.weight"].numpy())
        probe = {}
        for mode, nm in ((0, "index_lookups"), (1, "lookups_and_candidate_rows"), (2, "lookups_rows_and_tail_mass_every_token")):
            bv.head_cost_probe(seqs_[0], m_["m"], mode, emb_, *m_["IDX"], *m_["TAB"])
            best = 1e9
            for _ in range(5):
                t0 = time.perf_counter()
                for sq in seqs_:
                    bv.head_cost_probe(sq, m_["m"], mode, emb_, *m_["IDX"], *m_["TAB"])
                best = min(best, time.perf_counter() - t0)
            probe[nm + "_microseconds_per_token"] = 1e6 * best / sum(len(sq) - 1 for sq in seqs_)
        rr["non_core_cost_probe"] = probe
    dec = qc.decoder(m_["tok"])
    rr["sample_continuation"] = dec(ex[0][0][:PROMPT]) + " || " + dec(ex[0][0][PROMPT:])
    # how repetitive the greedy text is, measured on the text (words), not on tokens: share of distinct word 4-grams
    dist = []
    for r in ex:
        w = dec(r[0][PROMPT:]).split()
        g4 = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
        if g4:
            dist.append(len(set(g4)) / len(g4))
    rr["greedy_text_distinct_word_4gram_share_mean"] = float(np.mean(dist)) if dist else None
    R["runs"][run] = rr
    print(run, {k: v for k, v in rr.items() if k not in ("configs", "sample_continuation")}, flush=True)
    for cname, c in rr["configs"].items():
        print("   ", cname, round(c["new_tokens_per_s"]), "tok/s", round(c["generated_bytes_per_s"]), "bytes/s", flush=True)
    print("   ", rr["sample_continuation"][:300], flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"expq2_decode_{OUT}.json"), "w"), indent=1, ensure_ascii=False)
