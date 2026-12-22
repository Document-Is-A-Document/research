"""EXP-03c: the real lossless speculative-decoding loop (not a replay), with suffix-store drafts.

For each test prompt: decode with a KV cache, at every pass feed [unfed token, d_1..d_k], accept the
longest draft prefix that equals the model's own argmax, keep one extra model token, crop the cache.
Checks: (1) output equals the plain greedy reference from 03a token for token (losslessness),
        (2) number of passes equals the offline replay's count,
        (3) wall-clock of speculative vs plain greedy ON THE MACHINE THIS RUNS ON (label passed in),
        (4) alpha = marginal cost of one extra verified position relative to a one-token pass.

  python experiments/03c_speculative_loop.py [model_dir] [n_test] [k] [machine_label] [key=value ...]
Out: results/exp03c_loop_<model>.json

Optional key=value arguments after the four positional ones (added by worker r2 for the laptop kit; without
them the script behaves as before):
  device=auto|cuda|cpu   where the model runs (auto = cuda when available, the old behaviour)
  ks=2,4,8,16            several draft lengths in ONE process: plain greedy is timed once, then every k
                         (results under "by_k"; "configs" then holds the greedy run only)
  out=PATH               result file (relative to the repository root), so a laptop run never overwrites a cloud file
  ref=PATH               greedy reference / store file (default results/exp03_gen_<model>.json.gz)
  configs=a,b            subset of self+context,context
  threads=N              torch.set_num_threads(N)
  warmup=N               decode N prompts untimed first (a GPU's first passes are slow)
  greedy_again=1         time plain greedy a second time at the end (drift of the machine during the run)
  alpha_reps=N           repetitions per k in the alpha measurement (default 12)
Added by worker x1 (task x1; without them the script behaves as before):
  arms=PATH              JSON file {"arms": {name: {EditDrafter keyword arguments, "use_store": bool}}}: every arm is run
                         as an extra configuration "arm:<name>" through implementations/edit_drafts.py::decode (the
                         copy-pointer draft policies for edits); with ks= the arm's "k" is replaced by each k, else the
                         arm's own k is used. Same checks (token identity with the reference and with this run's greedy).
  skip=N                 start at test prompt N (default 0), so that several runs can cover different prompts
  alpha_ctx=N            number of cached positions in the alpha measurement: the prompt + generated tokens of the first
                         test item are cut or cycled to N (default: prompt + 64 generated tokens, as before)
The loop itself is implementations/spec_decode.py (unchanged logic); transformers API differences between
versions are handled in implementations/hf_compat.py.
"""
import gzip, json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from suffix_store import SuffixStore  # noqa: E402
from hf_compat import load_causal_lm, versions  # noqa: E402
from gpu_info import cuda_memory  # noqa: E402
import spec_decode  # noqa: E402

pos = sys.argv[1:5]                       # the four positional arguments, as before
opt = dict(a.split("=", 1) for a in sys.argv[5:])
model_dir = pos[0] if len(pos) > 0 else "models/SmolLM2-135M-Instruct"
n_test = int(pos[1]) if len(pos) > 1 else 100
K = int(pos[2]) if len(pos) > 2 else 16
machine = pos[3] if len(pos) > 3 else "unlabelled"
unknown = set(opt) - {"device", "ks", "out", "ref", "configs", "threads", "warmup", "greedy_again", "alpha_reps", "arms", "skip", "alpha_ctx"}
assert not unknown, f"unknown options {sorted(unknown)}"
name = os.path.basename(model_dir.rstrip("/\\"))
rp = lambda p: p if os.path.isabs(p) else os.path.join(ROOT, p)
KS = [int(x) for x in opt["ks"].split(",")] if "ks" in opt else [K]
MULTI = "ks" in opt
SPEC = [c for c in opt.get("configs", "self+context,context").split(",") if c]
assert set(SPEC) <= {"self+context", "context"}, SPEC
ref_path = rp(opt.get("ref", os.path.join("results", f"exp03_gen_{name}.json.gz")))
out_path = rp(opt.get("out", os.path.join("results", f"exp03c_loop_{name}.json")))
if "threads" in opt:
    torch.set_num_threads(int(opt["threads"]))
with gzip.open(ref_path, "rt") as f:
    G = json.load(f)
SEP, TAIL, MAX_N, EOS, MAX_NEW = G["vocab"] + 7, 16, 16, G["eos"], G["max_new"]
seq = []
for d in G["store"]:
    seq += d["prompt"][-TAIL:] + d["gen"] + [SEP]
store = SuffixStore(np.asarray(seq, dtype=np.int64), SEP, max_n=MAX_N)
dev = opt.get("device", "auto")
if dev == "auto":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
assert dev == "cpu" or torch.cuda.is_available(), "device=cuda requested but CUDA is not available"
model = load_causal_lm(os.path.join(ROOT, model_dir) if not os.path.isabs(model_dir) else model_dir, torch.float32).to(dev)


def decode(prompt, k, use_store=True, use_ctx=True):
    """returns (generated tokens, passes, drafted positions, seconds in model, seconds in drafting)"""
    return spec_decode.decode(model, prompt, k, store=store, use_store=use_store, use_ctx=use_ctx, dev=dev,
                              eos=EOS, max_new=MAX_NEW, max_n=MAX_N)


tests = G["test"][int(opt.get("skip", 0)):int(opt.get("skip", 0)) + n_test]
ARMS = {}
if "arms" in opt:
    import edit_drafts  # noqa: E402
    ARMS = json.load(open(rp(opt["arms"])))["arms"]


def decode_arm(prompt, spec, k=None):
    spec = dict(spec); use_store = spec.pop("use_store", False)
    if k is not None:
        spec["k"] = k
    dr = edit_drafts.EditDrafter(prompt, store=store if use_store else None, max_n=MAX_N, **spec)
    return edit_drafts.decode(model, prompt, dr, dev=dev, eos=EOS, max_new=MAX_NEW)[:5]
R = {"model": name, "machine": machine, "device": dev, "threads": torch.get_num_threads(), "k": KS[0], "n_test": len(tests),
     "store_tokens": len(seq), "configs": {}}
R.update(versions())
try:
    R["reference_file"] = os.path.relpath(ref_path, ROOT).replace(os.sep, "/")
except ValueError:                              # Windows: the file is on another drive than the repository
    R["reference_file"] = ref_path
R["reference_generated_on"] = {"test": G.get("test_generated_on", G.get("machine")), "store": G.get("store_generated_on", G.get("machine"))}
if dev == "cuda":
    R["gpu"] = torch.cuda.get_device_name(0)
R.update(cuda_memory("after_model_load", dev))
if MULTI:
    R["ks"] = KS
R["by_k"] = {}
for it in tests[:int(opt.get("warmup", 0))]:
    decode(it["prompt"], 0); decode(it["prompt"], KS[-1])
greedy_out = None


def run_config(kw, arm=None):
    T = P = Dr = 0; tm = td = 0.0; mism = 0; outs = []; tot_time = time.perf_counter()
    for it in tests:
        g, p, dr, a, b = decode(it["prompt"], **kw) if arm is None else decode_arm(it["prompt"], arm, kw.get("k"))
        T += len(g); P += p; Dr += dr; tm += a; td += b
        mism += int(g != it["gen"]); outs.append(g)
    wall = time.perf_counter() - tot_time
    r = {"tokens": T, "passes": P, "drafted_positions": Dr, "prompts_differing_from_reference": mism,
         "tokens_per_pass": T / P, "model_seconds": tm, "draft_seconds": td, "wall_seconds": wall,
         "tok_per_s": T / wall}
    if greedy_out is not None:                  # exactness on THIS machine: against the greedy run of this process
        r["prompts_differing_from_same_run_greedy"] = sum(int(a != b) for a, b in zip(outs, greedy_out))
    return r, outs


def save():
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path + ".tmp", "w") as f:
        json.dump(R, f, indent=1)
    for attempt in range(20):                   # Windows: a virus scanner or sync client may hold the file for a moment
        try:
            os.replace(out_path + ".tmp", out_path)
            return
        except PermissionError:
            time.sleep(0.5)
    os.replace(out_path + ".tmp", out_path)


R["configs"]["greedy"], greedy_out = run_config(dict(k=0))
print("greedy", R["configs"]["greedy"], flush=True)
if "out" in opt:
    save()                                      # partial results are kept; the file is complete when it has "alpha_by_k"
g = R["configs"]["greedy"]
for k in KS:
    R["by_k"][str(k)] = {}
    for cname in SPEC:
        r, _ = run_config(dict(k=k) if cname == "self+context" else dict(k=k, use_store=False))
        r["wall_clock_speedup_vs_greedy_same_machine"] = r["tok_per_s"] / g["tok_per_s"]
        R["by_k"][str(k)][cname] = r
        if not MULTI:
            R["configs"][cname] = r
        print(f"k={k}" if MULTI else "", cname, r, flush=True)
        if "out" in opt:
            save()
    for aname, spec in ARMS.items():
        r, _ = run_config(dict(k=k) if MULTI else {}, arm=spec)
        r["wall_clock_speedup_vs_greedy_same_machine"] = r["tok_per_s"] / g["tok_per_s"]
        r["arm"] = dict(spec, **({"k": k} if MULTI else {}))
        R["by_k"][str(k)]["arm:" + aname] = r
        print(f"k={k}" if MULTI else "", "arm:" + aname, r, flush=True)
        if "out" in opt:
            save()
if int(opt.get("greedy_again", 0)):
    r, _ = run_config(dict(k=0))
    r["tok_per_s_ratio_to_first_greedy_run"] = r["tok_per_s"] / g["tok_per_s"]
    R["configs"]["greedy_repeat_at_end"] = r
    print("greedy again", r, flush=True)

# alpha: cost of a pass over 1+k positions with a ~150-token cache, relative to k = 0
it = tests[0]
alpha_ctx = it["prompt"] + it["gen"][:64]
if "alpha_ctx" in opt:
    alpha_ctx = (it["prompt"] + it["gen"]) * (1 + int(opt["alpha_ctx"]) // len(it["prompt"] + it["gen"]))
    alpha_ctx = alpha_ctx[:int(opt["alpha_ctx"])]
    R["alpha_cached_positions"] = len(alpha_ctx)
R["pass_seconds_by_k"], R["alpha_by_k"] = spec_decode.measure_alpha(model, alpha_ctx, dev,
                                                                    reps=int(opt.get("alpha_reps", 12)))
R.update(cuda_memory("end", dev))
save()
print(R["alpha_by_k"])
