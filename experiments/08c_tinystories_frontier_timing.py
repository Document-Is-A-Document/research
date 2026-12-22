"""EXP-08c (worker p8): ONE timing session for the TinyStories two-level family and the published 1M / 3M models.

  OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python experiments/08c_tinystories_frontier_timing.py "machine label" ROUNDS OUT SPEC [SPEC ...]
     SPEC:  NAME        neural-tail model of 06d   (results/exp06_ts_NAME.json, data/ckpt/ts_NAME.pt)
            ct:NAME     count-tail model of 08a    (results/exp08_ts_NAME.json, data/ckpt/ts_NAME.pt)
            dense:1M    published TinyStories-1M / -3M with w7's compiled engine (functions of
                        experiments/06f_tinystories_dense_engine.py, loaded from that file unchanged)
Out: results/exp08_frontier_timing_<OUT>.json   (rewritten after every round)

Protocol (06e): greedy, KV cache, batch 1, ONE thread, 16-token prompt (ours: the separator and the first 15 tokens
of an evaluation story; dense: the first 16 GPT-2 tokens of the story), 100 new tokens, the first 200 evaluation
stories that do not occur verbatim in the raw train file (dup = 0, results/tinystories_eval_v1_flags.json). All
configurations are timed in this one process, interleaved, ROUNDS times (>= 5); best and median are reported.
Tokens/s = 20,000 / seconds; bytes/s = UTF-8 bytes of the decoded new tokens / seconds.

Configurations per neural-tail model:
  fast_exact      tiny_infer_fast.generate_escape_fast, tail on demand, int8 screen (exact greedy)
  fast_head_only  same engine, tail never evaluated (approximation)
  ref_exact       tiny_infer.generate_escape (reference engine, exact greedy)
per count-tail model:
  fast_exact      tiny_infer_tail.generate_tail_fast (exact greedy, no V*d product)
  fast_head_only  same, tail never consulted (approximation)
  ref_exact       tiny_infer_tail.generate_tail (reference step)
per dense model:
  dense_engine    06f generate (numba, BLAS matrix-vector products, full 50,257 x d output product)
The fast configurations are driven by a compiled loop over the 200 prompts (one call from Python per configuration
and round), so that the Python-to-numba call overhead (dozens of array arguments) is not charged to models that
need only ~0.5 ms per sequence; "fast_exact_python_loop" (smallest model only) is the same decoder called once per
prompt from Python as in 05e/06e, to show that overhead. Reference and dense engines are called per prompt.

Checks (stored per model): fast engine tokens == reference engine tokens (all 200 sequences, exact and head-only);
engine tokens == the PyTorch model's exact greedy token along the generated sequences; dense engine == PyTorch
KV-cache greedy loop on the first 10 prompts.
"""
import importlib.util, json, os, sys, time
import numpy as np
import torch
from numba import njit
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
import tiny_infer_tail as tt  # noqa: E402
import tinystories_common as tc  # noqa: E402
from escape_lm import Head  # noqa: E402
from escape_tail_lm import TailHead  # noqa: E402

machine, ROUNDS, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
SPECS = sys.argv[4:]
torch.set_num_threads(1)
PROMPT, NEW, NSEQ = 16, 100, 200
inf = tc.info()
V, SEP = inf["vocab"], inf["sep_id"]
tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"))
ev = tc.load_eval().astype(np.int64)
story_starts = np.flatnonzero(ev[:-1] == SEP)
# as 06e, but only stories that are NOT verbatim in the raw train file (dup = 0 in results/tinystories_eval_v1_flags.json;
# DATA CONTAMINATION NOTICE in experiments/tasks/COMMON.md): a prompt from a memorised story would be continued from the index
DUP = json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))["dup"]
assert len(DUP) == len(story_starts)
starts = [int(s) for k, (s, e) in enumerate(zip(story_starts, list(story_starts[1:]) + [len(ev)])) if e - s >= 40 and not DUP[k]][:NSEQ]
assert len(starts) == NSEQ
PROMPTS = np.ascontiguousarray(np.stack([ev[s:s + PROMPT] for s in starts]))


@njit(cache=True)
def batch_escape_fast(prompts, n_new, m, mode, *args):
    out = np.zeros((prompts.shape[0], prompts.shape[1] + n_new), dtype=np.int64)
    tails = 0
    for i in range(prompts.shape[0]):
        r = tf.generate_escape_fast(prompts[i], n_new, m, mode, *args)
        out[i] = r[0]; tails += r[1]
    return out, tails


@njit(cache=True)
def batch_tail_fast(prompts, n_new, m, mode, *args):
    out = np.zeros((prompts.shape[0], prompts.shape[1] + n_new), dtype=np.int64)
    ncmp = 0; ntail = 0
    for i in range(prompts.shape[0]):
        r = tt.generate_tail_fast(prompts[i], n_new, m, mode, *args)
        out[i] = r[0]; ncmp += r[1]; ntail += r[2]
    return out, ncmp, ntail


def our_bytes(seqs):
    return int(sum(len(tk.decode([int(t) for t in s[PROMPT:]], skip_special_tokens=False).encode("utf-8")) for s in seqs))


R = {"machine": machine, "threads": 1, "rounds": ROUNDS, "prompt_tokens": PROMPT, "new_tokens": NEW, "sequences": NSEQ,
     "protocol": "06e with prompts from the first 200 evaluation stories with dup = 0: 16-token prompt, 100 new tokens, greedy, KV cache, one thread; all configs interleaved in one process",
     "models": {}, "config_order": []}
out_path = os.path.join(ROOT, "results", f"exp08_frontier_timing_{OUT}.json")
CONFIGS = []            # (model key, config name, fn() -> (seqs [N, 116] or list, info dict))
IDX_CACHE = {}


def get_index(n_index):
    if n_index not in IDX_CACHE:
        IDX = tc.cached_index(n_index, V)
        IDX_CACHE[n_index] = (IDX, tf.prepare_index_escape(*IDX))
    return IDX_CACHE[n_index]


def add_ours(spec):
    count = spec.startswith("ct:")
    name = spec[3:] if count else spec
    meta = json.load(open(os.path.join(ROOT, "results", f"exp08_ts_{name}.json" if count else f"exp06_ts_{name}.json")))
    A = meta["args"]
    m, d, L = int(A["m"]), int(A["d"]), int(A["L"])
    state = torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{name}.pt"), map_location="cpu")
    W, heads, ew, eb, a, off = ti.load_escape(state)
    IDX, E = get_index(int(meta["index_tokens"]))
    FW = tf.prepare(W)
    row = {"kind": "two-level, count tail (%s)" % A["tail"] if count else "two-level, neural tail", "d": d, "L": L, "m": m,
           "heads": int(heads), "core_params": meta["core_params"], "total_trainable_params": meta["total_trainable_params"],
           "eval_bits_per_byte_excl_first_token_all_stories_CONTAMINATED": meta["eval"]["bits_per_byte_excl_first_token"],
           "eval_bits_per_byte_content_all_stories_CONTAMINATED": meta["eval"]["bits_per_byte_content"], "configs": {}}
    R["models"][spec] = row
    if count:
        z = np.load(os.path.join(ROOT, "data", "idx", f"ts_bpe8k_tail_{A['tail']}_{int(meta['index_tokens'])}_K{m + 1}.npz"))
        TAB = tuple(z[f"a{i}"] for i in range(6))
        row["tail_table_bytes"] = int(sum(x.nbytes for x in TAB))
        fa = (*FW, heads, ew, eb, a, off, *E, *TAB)
        ra = (*W, heads, ew, eb, a, off, *IDX, *TAB)

        def f_exact():
            o, c, n = batch_tail_fast(PROMPTS, NEW, m, 0, *fa)
            return o, {"tail_comparisons_per_new_token": c / (NSEQ * NEW), "tail_tokens_emitted_per_new_token": n / (NSEQ * NEW)}

        def f_head():
            return batch_tail_fast(PROMPTS, NEW, m, 2, *fa)[0], {}

        def f_ref():
            res = [tt.generate_tail(p, NEW, m, 0, *ra) for p in PROMPTS]
            return np.stack([r[0] for r in res]), {"tail_comparisons_per_new_token": sum(r[1] for r in res) / (NSEQ * NEW)}

        def f_ref_head():
            return np.stack([tt.generate_tail(p, NEW, m, 2, *ra)[0] for p in PROMPTS]), {}
        model = TailHead(V, d, L, W[1].shape[0], m, IDX, TAB, 0, True, False).eval()
        model.load_state_dict(state)
        pt_exact = lambda x: model.logp(x, torch.zeros_like(x))["exact_tok"]
    else:
        SC = tf.prepare_screen(FW[0])
        fa = (*FW, heads, ew, eb, a, off, *E, *SC)
        ra = (*W, heads, ew, eb, a, off, *IDX)

        def f_exact():
            o, n = batch_escape_fast(PROMPTS, NEW, m, 0, *fa)
            return o, {"tail_evaluations_per_new_token": n / (NSEQ * NEW)}

        def f_head():
            return batch_escape_fast(PROMPTS, NEW, m, 2, *fa)[0], {}

        def f_ref():
            res = [ti.generate_escape(p, NEW, m, 0, *ra) for p in PROMPTS]
            return np.stack([r[0] for r in res]), {"tail_evaluations_per_new_token": sum(r[1] for r in res) / (NSEQ * NEW)}

        def f_ref_head():
            return np.stack([ti.generate_escape(p, NEW, m, 2, *ra)[0] for p in PROMPTS]), {}
        model = Head(V, d, L, W[1].shape[0], m, IDX, 0, True).eval()
        model.load_state_dict(state)
        pt_exact = lambda x: model.logp(x, torch.zeros_like(x))[4]
    # ---- checks (also the warm-up / compilation of every function) ----
    ex, _ = f_exact(); ho, _ = f_head(); rx, _ = f_ref(); rh, _ = f_ref_head()
    row["check_fast_exact_tokens_equal_reference_engine"] = bool((ex == rx).all())
    row["check_fast_exact_sequences_equal_reference_engine"] = float((ex == rx).all(1).mean())
    row["check_fast_head_only_tokens_equal_reference_engine"] = bool((ho == rh).all())
    row["head_only_sequences_identical_to_exact"] = float((ho == ex).all(1).mean())
    agree = []
    with torch.no_grad():
        for b in range(0, NSEQ, 50):
            x = torch.from_numpy(ex[b:b + 50, :-1])
            agree.append((pt_exact(x)[:, PROMPT - 1:] == torch.from_numpy(ex[b:b + 50, PROMPT:])).numpy())
    agree = np.concatenate(agree)
    row["check_engine_tokens_equal_pytorch_exact_greedy"] = float(agree.mean())
    row["check_engine_tokens_checked_against_pytorch"] = int(agree.size)
    row["generated_utf8_bytes_exact"] = our_bytes(ex); row["generated_utf8_bytes_head_only"] = our_bytes(ho)
    row["sample_continuation"] = tk.decode([int(t) for t in ex[0][:PROMPT]]) + " || " + tk.decode([int(t) for t in ex[0][PROMPT:]])
    del model
    CONFIGS.append((spec, "fast_exact", f_exact, row["generated_utf8_bytes_exact"]))
    CONFIGS.append((spec, "fast_head_only", f_head, row["generated_utf8_bytes_head_only"]))
    CONFIGS.append((spec, "ref_exact", f_ref, row["generated_utf8_bytes_exact"]))
    if d <= 64 and L == 1 and not count:
        def f_py():
            res = [tf.generate_escape_fast(p, NEW, m, 0, *fa) for p in PROMPTS]
            return np.stack([r[0] for r in res]), {}
        f_py()
        CONFIGS.append((spec, "fast_exact_python_loop", f_py, row["generated_utf8_bytes_exact"]))
    print(spec, {k: v for k, v in row.items() if k.startswith("check") or k.startswith("head_only")}, flush=True)


DENSE = None


def add_dense(spec):
    global DENSE
    size = spec.split(":")[1]
    if DENSE is None:                                         # the function definitions of 06f, source unchanged
        src = open(os.path.join(ROOT, "experiments", "06f_tinystories_dense_engine.py")).read()
        cut = src.index('\nrepo = f"')
        tmp = os.path.join(ROOT, "data", "p8_tmp")
        os.makedirs(tmp, exist_ok=True)
        open(os.path.join(tmp, "dense06f_funcs.py"), "w").write(src[:cut] + "\n")
        sp = importlib.util.spec_from_file_location("dense06f_funcs", os.path.join(tmp, "dense06f_funcs.py"))
        DENSE = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(DENSE)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    repo = f"roneneldan/TinyStories-{size}"
    cache = os.path.join(ROOT, "models", "hf")
    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=cache)
    model = AutoModelForCausalLM.from_pretrained(repo, cache_dir=cache).eval()
    cfg = model.config
    sd = model.state_dict()
    g = lambda k: np.ascontiguousarray(sd[k].detach().numpy().astype(np.float32))
    L = cfg.num_layers
    st = lambda f: np.ascontiguousarray(np.stack([g(f"transformer.h.{l}.{f}") for l in range(L)]))
    qkv = np.ascontiguousarray(np.stack([np.concatenate([g(f"transformer.h.{l}.attn.attention.{p}_proj.weight") for p in "qkv"]) for l in range(L)]))
    W = (g("transformer.wte.weight"), g("transformer.wpe.weight"), st("ln_1.weight"), st("ln_1.bias"), qkv,
         st("attn.attention.out_proj.weight"), st("attn.attention.out_proj.bias"), st("ln_2.weight"), st("ln_2.bias"),
         st("mlp.c_fc.weight"), st("mlp.c_fc.bias"), st("mlp.c_proj.weight"), st("mlp.c_proj.bias"),
         g("transformer.ln_f.weight"), g("transformer.ln_f.bias"))
    heads, d = cfg.num_heads, cfg.hidden_size
    stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
    prompts = []
    for k, s in enumerate(stories):
        if DUP[k]:
            continue
        t = tok(s, add_special_tokens=False)["input_ids"]
        if len(t) >= PROMPT:
            prompts.append(np.asarray(t[:PROMPT], dtype=np.int64))
        if len(prompts) == NSEQ:
            break
    assert len(prompts) == NSEQ

    def f():
        return [DENSE.generate(p, NEW, *W, heads) for p in prompts], {}
    DENSE.generate(prompts[0], 4, *W, heads)
    res, _ = f()
    nb = int(sum(len(tok.decode(r[PROMPT:]).encode("utf-8")) for r in res))

    def gen_manual(p):
        out = model(input_ids=p, use_cache=True)
        pkv = out.past_key_values
        nxt = out.logits[0, -1].argmax()
        o = [int(nxt)]
        for _ in range(NEW - 1):
            out = model(input_ids=nxt.view(1, 1), past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            nxt = out.logits[0, -1].argmax()
            o.append(int(nxt))
        return np.asarray(o)
    with torch.no_grad():
        same = [bool((res[i][PROMPT:] == gen_manual(torch.from_numpy(prompts[i])[None])).all()) for i in range(10)]
    R["models"][spec] = {"kind": "published dense model, 06f engine", "model": repo, "d": d, "L": L, "heads": int(heads),
                         "vocab": int(cfg.vocab_size),
                         "madds_per_token_core": int(L * (4 * d * d + 2 * d * (cfg.intermediate_size or 4 * d))),
                         "madds_per_token_output_layer": int(cfg.vocab_size * d), "generated_utf8_bytes": nb,
                         "check_greedy_sequences_identical_to_pytorch_of_10": int(sum(same)), "configs": {}}
    del model
    CONFIGS.append((spec, "dense_engine", f, nb))
    print(spec, "bytes", nb, "pytorch check", sum(same), "of 10", flush=True)


for spec in SPECS:
    (add_dense if spec.startswith("dense:") else add_ours)(spec)
R["config_order"] = [f"{s}/{c}" for s, c, _, _ in CONFIGS]
R["setup_finished_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
for rnd in range(ROUNDS):
    order = CONFIGS if rnd % 2 == 0 else CONFIGS[::-1]        # alternate the direction so that drift is not aligned with one model
    for spec, cname, fn, nb in order:
        t0 = time.perf_counter()
        seqs, info = fn()
        el = time.perf_counter() - t0
        c = R["models"][spec]["configs"].setdefault(cname, {"seconds_all_rounds": [], "generated_utf8_bytes": nb})
        c["seconds_all_rounds"].append(el)
        c.update(info)
    for spec, cname, _, nb in CONFIGS:
        c = R["models"][spec]["configs"][cname]
        s = np.array(c["seconds_all_rounds"])
        c.update(tok_per_s_best=NSEQ * NEW / s.min(), tok_per_s_median=NSEQ * NEW / float(np.median(s)),
                 bytes_per_s_best=nb / s.min(), bytes_per_s_median=nb / float(np.median(s)))
    R["rounds_done"] = rnd + 1
    R["finished_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    json.dump(R, open(out_path, "w"), indent=1)
    print("round", rnd + 1, "done", R["finished_utc"], flush=True)
for spec, cname, _, _ in CONFIGS:
    c = R["models"][spec]["configs"][cname]
    print(f"{spec:22s} {cname:24s} tok/s best {c['tok_per_s_best']:9.0f} median {c['tok_per_s_median']:9.0f}   bytes/s best {c['bytes_per_s_best']:9.0f} median {c['bytes_per_s_median']:9.0f}")
