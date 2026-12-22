"""EXP-03a: greedy outputs of a SmolLM2 chat model on Dolly prompts (store prompts + disjoint test prompts).

Token sequences are hardware-independent (up to floating-point ties); the timings written by this
script are whatever machine it ran on and are labelled with `machine` in the output.

  python experiments/03a_generate.py [model_dir] [n_store] [n_test] [batch] [machine_label] [key=value ...]

Out: results/exp03_gen_<model>.json.gz
  test : batch-1, unpadded greedy generation (the exact reference for replay)       -> timed
  store: left-padded batched greedy generation (draft material only, need not be exact) -> timed

Optional key=value arguments after the five positional ones (worker r2, for the laptop kit; without them the
script behaves as before):
  test_only=1   regenerate ONLY the greedy outputs of the first n_test test prompts of an existing file (the stored
                prompt token ids are reused, so the prompts are identical) on this machine and keep that file's store
                unchanged. For the case where a GPU's greedy outputs differ from the cloud CPU reference through
                floating-point ties. The existing file is never overwritten: the result goes to out=.
  ref=PATH      the existing file (default results/exp03_gen_<model>.json.gz)
  out=PATH      where to write (default with test_only=1: results/exp03_gen_<model>_testregen.json.gz)
  device=auto|cuda|cpu
"""
import gzip, json, os, sys, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_dir = sys.argv[1] if len(sys.argv) > 1 else "models/SmolLM2-135M-Instruct"
n_store = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
n_test = int(sys.argv[3]) if len(sys.argv) > 3 else 200
batch = int(sys.argv[4]) if len(sys.argv) > 4 else 16
machine = sys.argv[5] if len(sys.argv) > 5 else "unlabelled"
opt = dict(a.split("=", 1) for a in sys.argv[6:])
assert not set(opt) - {"test_only", "ref", "out", "device"}, f"unknown options {sorted(opt)}"
TEST_ONLY = bool(int(opt.get("test_only", 0)))
MAX_NEW, CTX_CHARS, SEED = 128, 600, 0
name = os.path.basename(model_dir.rstrip("/\\"))
rp = lambda p: p if os.path.isabs(p) else os.path.join(ROOT, p)
ref_path = rp(opt.get("ref", os.path.join("results", f"exp03_gen_{name}.json.gz")))
out_path = rp(opt.get("out", os.path.join("results", f"exp03_gen_{name}{'_testregen' if TEST_ONLY else ''}.json.gz")))
assert not TEST_ONLY or os.path.abspath(out_path) != os.path.abspath(ref_path), "test_only=1 must not overwrite the reference file"
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from hf_compat import load_causal_lm  # noqa: E402

torch.manual_seed(SEED)
tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, model_dir))
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
model = load_causal_lm(os.path.join(ROOT, model_dir), torch.float32)        # dtype / torch_dtype handled for both API versions
dev = opt.get("device", "auto")
if dev == "auto":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
model.to(dev)

if not TEST_ONLY:
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", "dolly", "databricks-dolly-15k.jsonl"), encoding="utf-8")]
    perm = np.random.default_rng(SEED).permutation(len(rows))
    test_idx, store_idx = perm[:n_test], perm[n_test:n_test + n_store]


def prompt_ids(r):
    text = r["instruction"].strip()
    if r.get("context", "").strip():
        text += "\n\n" + r["context"].strip()[:CTX_CHARS]
    s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    return tok(s, add_special_tokens=False)["input_ids"]


def human_ids(r):
    return tok(r["response"].strip(), add_special_tokens=False)["input_ids"][:MAX_NEW] + [tok.eos_token_id]


def strip(gen):
    """cut after the first EOS (kept), drop padding."""
    gen = [int(x) for x in gen]
    if tok.eos_token_id in gen:
        gen = gen[:gen.index(tok.eos_token_id) + 1]
    return gen


@torch.no_grad()
def generate(batch_prompts):
    L = max(len(p) for p in batch_prompts)
    ids = torch.full((len(batch_prompts), L), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(batch_prompts), L), dtype=torch.long)
    for i, p in enumerate(batch_prompts):
        ids[i, L - len(p):] = torch.tensor(p); att[i, L - len(p):] = 1
    out = model.generate(ids.to(dev), attention_mask=att.to(dev), do_sample=False, max_new_tokens=MAX_NEW,
                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    return [strip(o[L:].tolist()) for o in out]


def save(obj):
    with gzip.open(out_path + ".tmp", "wt", encoding="utf-8") as f:
        json.dump(obj, f)
    for attempt in range(20):                   # Windows: a virus scanner or sync client may hold the file for a moment
        try:
            os.replace(out_path + ".tmp", out_path)
            return
        except PermissionError:
            time.sleep(0.5)
    os.replace(out_path + ".tmp", out_path)


if TEST_ONLY:
    with gzip.open(ref_path, "rt", encoding="utf-8") as f:
        G = json.load(f)
    assert G["eos"] == tok.eos_token_id and G["max_new"] == MAX_NEW, "reference file was made with other settings"
    res = dict(G)
    res.update({"machine": machine, "device": dev, "torch": torch.__version__, "threads": torch.get_num_threads(),
                "test_generated_on": machine, "store_generated_on": G.get("store_generated_on", G.get("machine")),
                "test_regenerated_from": os.path.basename(ref_path),
                "note": "test_only=1: 'test' was regenerated on the machine named in test_generated_on from the stored "
                        "prompt token ids; 'store' and its timings are copied unchanged from the reference file",
                "test": []})
    t0 = time.time(); ntok = 0; differ = []
    for j, it in enumerate(G["test"][:n_test]):
        g = generate([it["prompt"]])[0]; ntok += len(g)
        new = dict(it); new["gen"] = g
        if g != it["gen"]:
            differ.append(j); new["gen_in_reference_file"] = it["gen"]
            new["first_differing_position"] = next((i for i, (a, b) in enumerate(zip(g, it["gen"])) if a != b), min(len(g), len(it["gen"])))
        res["test"].append(new)
        if j % 50 == 0:
            print(f"test {j}/{min(n_test, len(G['test']))} {ntok / (time.time() - t0):.1f} tok/s", flush=True)
    res["test_seconds"], res["test_tokens"] = time.time() - t0, ntok
    res["test_tok_per_s_batch1"] = ntok / res["test_seconds"]
    res["test_prompts_differing_from_reference_file"] = len(differ)
    res["test_prompts_differing_from_reference_file_indices"] = differ
    save(res)
    print("done (test only)", out_path, len(differ), "of", len(res["test"]), "prompts differ from", ref_path, flush=True)
    sys.exit(0)

res = {"model": name, "machine": machine, "device": dev, "torch": torch.__version__, "threads": torch.get_num_threads(),
       "seed": SEED, "max_new": MAX_NEW, "ctx_chars": CTX_CHARS, "eos": tok.eos_token_id, "vocab": len(tok),
       "test": [], "store": []}

t0 = time.time(); ntok = 0
for j, i in enumerate(test_idx):
    r = rows[i]; p = prompt_ids(r)
    g = generate([p])[0]; ntok += len(g)
    res["test"].append({"row": int(i), "category": r["category"], "prompt": p, "gen": g, "human": human_ids(r)})
    if j % 50 == 0:
        print(f"test {j}/{n_test} {ntok / (time.time() - t0):.1f} tok/s", flush=True)
res["test_seconds"], res["test_tokens"] = time.time() - t0, ntok
res["test_tok_per_s_batch1"] = ntok / res["test_seconds"]
save(res)

plen = [len(prompt_ids(rows[i])) for i in store_idx]
MAX_PROMPT = 1024                      # a few Dolly instructions are thousands of tokens long; skip them (count recorded)
res["store_prompts_skipped_too_long"] = int(sum(l > MAX_PROMPT for l in plen))
order = sorted((j for j in range(len(store_idx)) if plen[j] <= MAX_PROMPT), key=lambda j: plen[j])
t0 = time.time(); ntok = 0
for b in range(0, len(order), batch):
    idx = [store_idx[j] for j in order[b:b + batch]]
    ps = [prompt_ids(rows[i]) for i in idx]
    gs = generate(ps)
    for i, p, g in zip(idx, ps, gs):
        r = rows[i]; ntok += len(g)
        res["store"].append({"row": int(i), "category": r["category"], "prompt": p, "gen": g, "human": human_ids(r)})
    if (b // batch) % 10 == 0:
        el = time.time() - t0
        print(f"store {b}/{len(order)} {ntok / el:.1f} tok/s, {el:.0f}s", flush=True)
        res["store_seconds"], res["store_tokens"] = el, ntok
        save(res)
res["store_seconds"], res["store_tokens"] = time.time() - t0, ntok
res["store_tok_per_s_batched"] = ntok / res["store_seconds"]
save(res)
print("done", out_path, res["test_tok_per_s_batch1"], res["store_tok_per_s_batched"])
