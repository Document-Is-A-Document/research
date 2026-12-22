"""EXP-10f (worker p10): the real lossless speculative loop with the draft head (port of 03c).

For each test prompt, in the same session and interleaved prompt by prompt:
  greedy            plain KV-cache greedy decoding with the same code path (the wall-clock baseline)
  index             03c: context store + suffix store of own answers
  head              the head's chain, started from the true state of the target after every pass
  fused             the head's chain with the tuned logit priors on the index candidates (10d)
  switch            index chain if match order >= n (10d), else the head's chain
  treeN / ftreeN    static N-node tree of the head / of the fused ranking (shapes from 10d), verified in ONE pass with
                    a tree attention mask; ftree uses the index chain at the first pass; treeN+idx adds the 16-token
                    index chain as one more branch
Checks: (1) every output equals the stored plain-greedy reference token for token; (2) passes per prompt equal
the offline replay (10c/10d) of the same policy; (3) wall-clock on THIS machine, split into target / drafter.

  python experiments/10f_head_loop.py <head tag> <n_test> <k> [configs=greedy,index,head,fused] [threads] [machine]
Out: results/exp10f_loop_<model>_<tag>_k<k>.json
"""
import gzip, importlib.util, json, os, sys, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from suffix_store import SuffixStore  # noqa: E402
from draft_head import load_head, HeadRunner  # noqa: E402
from head_spec_loop import spec_decode, spec_decode_tree, NullDrafter, IndexDrafter, HeadDrafter, HeadTreeDrafter  # noqa: E402

tag = sys.argv[1]
n_test = int(sys.argv[2]) if len(sys.argv) > 2 else 100
K = int(sys.argv[3]) if len(sys.argv) > 3 else 16
configs = (sys.argv[4] if len(sys.argv) > 4 else "greedy,index,head,fused").split(",")
threads = int(sys.argv[5]) if len(sys.argv) > 5 else 4
machine = sys.argv[6] if len(sys.argv) > 6 else "cloud CPU child container, not target hardware"
name = os.environ.get("P10_MODEL", "SmolLM2-135M-Instruct")
torch.set_num_threads(threads)
D = os.path.join(ROOT, "data", "p10", name)
G = json.load(gzip.open(os.path.join(ROOT, "results", f"exp03_gen_{name}.json.gz"), "rt"))
SEP, TAIL, MAX_N, EOS, MAX_NEW = G["vocab"] + 7, 16, 16, G["eos"], G["max_new"]
# de-duplicated suffix store: no entry whose prompt is token-identical to a test prompt (see 10c)
test_keys = {tuple(d["prompt"]) for d in G["test"]}
store_keys = {tuple(d["prompt"]) for d in G["store"]}
store_docs = [d for d in G["store"] if tuple(d["prompt"]) not in test_keys]
seq = []
for d in store_docs:
    seq += d["prompt"][-TAIL:] + d["gen"] + [SEP]
store = SuffixStore(np.asarray(seq, dtype=np.int64), SEP, max_n=MAX_N)
model = AutoModelForCausalLM.from_pretrained(os.path.join(ROOT, "models", name), dtype=torch.float32).eval()
emb = model.lm_head.weight.detach()
head, ck = load_head(os.path.join(D, f"head_{tag.split('@')[0]}.pt"), emb)
SL = int(tag.split("@sl")[1]) if "@sl" in tag else 0        # "<head>@sl4096": the head chooses among 4,096 frequent tokens + the prompt's
shortlist = None
if SL:
    fq = np.zeros(G["vocab"], np.int64)
    for d in store_docs:
        np.add.at(fq, d["gen"], 1)
    shortlist = torch.from_numpy(np.sort(np.argsort(-fq)[:SL]).copy())
feat_names = ck["extra"]["feat_names"]
grab = {}
extra_state = None
if "pen" in feat_names:
    model.model.layers[-1].register_forward_pre_hook(
        lambda m, a, k: grab.__setitem__("pen", (a[0] if a else k["hidden_states"]).detach()), with_kwargs=True)
    extra_state = lambda: grab["pen"]
    assert feat_names == ["final", "pen"], "the loop supports heads reading the final state or final + penultimate"

# policies of the offline replay (boost tables, switch threshold) and its per-prompt pass counts
spec = importlib.util.spec_from_file_location("pol", os.path.join(ROOT, "experiments", "10d_policies.py"))
# with a shortlist tag the replay of that tag is used if it exists, otherwise the policy settings of the base head
# are used and the comparison with the replay is skipped
rtag = tag if os.path.exists(os.path.join(D, f"replay_{tag}_test.npz")) else tag.split("@")[0]
HAVE_REPLAY = rtag == tag
sys.argv = ["10d", rtag, name]
pol = importlib.util.module_from_spec(spec); spec.loader.exec_module(pol)
PJ = json.load(open(os.path.join(ROOT, "results", f"exp10d_policies_{name}_{rtag}.json")))
Bc, Bs = pol.table(PJ["fused"]["bias_context"]), pol.table(PJ["fused"]["bias_store"])
n_sw = PJ["switch"][str(K)]["n_chosen_on_val"] if str(K) in PJ["switch"] else PJ["switch"]["16"]["n_chosen_on_val"]
rep = pol.Rep("test", keep="all")


START = int(os.environ.get("P10_START", "0"))          # first test prompt of this run (prompts START .. START + n_test - 1)


def replay_passes(policy):
    L = policy[0]
    out = []
    for i in range(START, min(START + n_test, rep.nd)):
        a, T = int(rep.off[i]), int(rep.Ts[i]); t = p = 0
        while t < T:
            t += min(int(L[a + t]) + 1, T - t); p += 1
        out.append(p)
    return out


FAST = os.environ.get("P10_FAST", "0") == "1"        # chains use the folded numpy path of the head instead of PyTorch
if FAST:
    from draft_head_fast import FastHead


def chain_runner():
    return FastHead(head) if FAST else HeadRunner(head)


def make(c):
    if c == "greedy":
        return NullDrafter(), None
    if c == "index":
        return IndexDrafter(K, store, True, MAX_N), pol.index_policy(rep, K)[:3]
    if c == "head":
        return HeadDrafter(chain_runner(), K, "head"), pol.head_policy(rep, K)
    if c == "fused":
        return HeadDrafter(chain_runner(), K, "fused", store, True, Bc=Bc, Bs=Bs, max_n=MAX_N), pol.fused_policy(rep, K, Bc, Bs)
    if c == "switch":
        return HeadDrafter(chain_runner(), K, "switch", store, True, n_thr=n_sw, max_n=MAX_N), pol.switch_policy(rep, K, n_sw)
    if c.startswith("tree") or c.startswith("ftree"):
        fused = c.startswith("ftree")
        idx = c.endswith("+idx")
        N = c.replace("ftree", "").replace("tree", "").replace("+idx", "")
        e = PJ["trees"][N]
        shape = [tuple(p) for p in e["fused_tree_nodes" if fused else "head_tree_nodes"]]
        if fused:
            fr = pol.fused_rank(rep, Bc, Bs)
            L, n, hs = pol.tree_policy(rep, fr, set(shape))
            Li, di, _, _ = pol.index_policy(rep, 16)
            first = rep.t == 0
            return (HeadTreeDrafter(HeadRunner(head), shape, "fused", store, True, Bc=Bc, Bs=Bs, max_n=MAX_N),
                    (np.where(first, Li, L), np.where(first, di, n), hs))
        rk = np.where(rep.valid, np.minimum(rep.rank, 99), 99)
        if idx:
            return HeadTreeDrafter(HeadRunner(head), shape, "head", store, True, idx_k=16, max_n=MAX_N), pol.tree_policy(rep, rk, set(shape), idx_k=16)
        return HeadTreeDrafter(HeadRunner(head), shape, "head"), pol.tree_policy(rep, rk, set(shape))
    raise ValueError(c)


drafters = {c: make(c) for c in configs}
for c in configs:
    if hasattr(drafters[c][0], "shortlist"):
        drafters[c][0].shortlist = shortlist
tests = G["test"][START:START + n_test]
acc = {c: dict(tokens=0, passes=0, drafted=0, mism=0, tm=0.0, td=0.0, wall=0.0, passes_per_prompt=[], tokens_per_prompt=[]) for c in configs}
twin = [tuple(it["prompt"]) in store_keys for it in tests]            # test prompts with an identical prompt in the original store
t_start = time.time()
for i, it in enumerate(tests):
    for c in configs:
        dr = drafters[c][0]
        t0 = time.perf_counter()
        if hasattr(dr, "draft_tree"):
            g, p, drn, a, b = spec_decode_tree(model, it["prompt"], dr, EOS, MAX_NEW)
        else:
            g, p, drn, a, b = spec_decode(model, it["prompt"], dr, EOS, MAX_NEW, extra_state=extra_state)
        w = time.perf_counter() - t0
        A = acc[c]
        A["tokens"] += len(g); A["passes"] += p; A["drafted"] += drn; A["tm"] += a; A["td"] += b; A["wall"] += w
        A["mism"] += int(g != it["gen"]); A["passes_per_prompt"].append(p); A["tokens_per_prompt"].append(len(g))
    if i % 10 == 0:
        print(i, {c: (acc[c]["passes"], round(acc[c]["tokens"] / acc[c]["wall"], 1)) for c in configs}, f"{time.time() - t_start:.0f}s", flush=True)

R = {"model": name, "head": tag, "policy_settings_from": rtag, "first_prompt": START, "machine": machine, "threads": threads, "head_path": "numpy (folded)" if FAST else "pytorch", "k": K, "n_test": len(tests), "store_tokens": len(seq),
     "switch_n": n_sw, "bias_context": PJ["fused"]["bias_context"], "bias_store": PJ["fused"]["bias_store"], "configs": {}}
for c in configs:
    A = acc[c]
    e = {"tokens": A["tokens"], "passes": A["passes"], "drafted_positions": A["drafted"], "prompts_differing_from_reference": A["mism"],
         "tokens_per_pass": A["tokens"] / A["passes"], "target_seconds": A["tm"], "drafter_seconds": A["td"], "wall_seconds": A["wall"],
         "tok_per_s": A["tokens"] / A["wall"], "target_ms_per_pass": 1e3 * A["tm"] / A["passes"],
         "drafter_ms_per_pass": 1e3 * A["td"] / A["passes"]}
    nt_tok = sum(t for t, w in zip(A["tokens_per_prompt"], twin) if not w); nt_pass = sum(p for p, w in zip(A["passes_per_prompt"], twin) if not w)
    e["prompts_without_identical_store_prompt"] = {"prompts": int(len(tests) - sum(twin)), "tokens": nt_tok, "passes": nt_pass,
                                                   "tokens_per_pass": nt_tok / max(nt_pass, 1)}
    if drafters[c][1] is not None and HAVE_REPLAY:
        rp = replay_passes(drafters[c][1])
        e["replay_passes"] = int(sum(rp))
        e["prompts_without_identical_store_prompt"]["replay_passes"] = int(sum(p for p, w in zip(rp, twin) if not w))
        e["prompts_with_pass_count_different_from_replay"] = int(sum(x != y for x, y in zip(rp, A["passes_per_prompt"])))
    if hasattr(drafters[c][0], "head_steps"):
        e["head_steps"] = drafters[c][0].head_steps
        e["drafter_us_per_head_step"] = 1e6 * A["td"] / max(drafters[c][0].head_steps, 1)
    R["configs"][c] = e
g = R["configs"].get("greedy")
if g:
    for c in configs:
        e = R["configs"][c]
        e["wall_clock_ratio_vs_greedy_same_session"] = e["tok_per_s"] / g["tok_per_s"]
        if c != "greedy" and e["drafted_positions"]:
            # alpha in the loop: extra target time per pass, per drafted position, relative to a greedy pass
            e["alpha_in_loop"] = (e["target_ms_per_pass"] / g["target_ms_per_pass"] - 1) / (e["drafted_positions"] / e["passes"])
    suffix = os.environ.get("P10_SUFFIX", "")
    json.dump(R, open(os.path.join(ROOT, "results", f"exp10f_loop_{name}_{tag}_k{K}{suffix}.json"), "w"), indent=1)
print(json.dumps(R, indent=1))
