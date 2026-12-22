"""EXP-10e (worker p10): cost of a draft head per drafted token.

  multiply-adds (from the architecture) and measured microseconds ON ONE CPU THREAD of this cloud container
  (not target hardware), PyTorch path (HeadRunner.draft) and a numpy/BLAS path that folds the head into four
  matrices (implementations/draft_head_fast.py; no framework overhead).

Timings: 1 thread, best of 3 repeats of `reps` draft calls each, context = the first 80 saved positions of a
test prompt.  Also times one single-token pass of the target on 1 and on 4 threads with a 150-token cache, so
c_d / c_0 can be formed on this machine.

  python experiments/10e_head_cost.py <tag>[,<tag>...] [model]
Out: results/exp10e_head_cost_<model>.json
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from draft_head import load_head, HeadRunner  # noqa: E402

tags = sys.argv[1].split(",")
name = sys.argv[2] if len(sys.argv) > 2 else "SmolLM2-135M-Instruct"
D = os.path.join(ROOT, "data", "p10", name)
torch.set_num_threads(1)
from safetensors.torch import load_file  # noqa: E402
emb = load_file(os.path.join(ROOT, "models", name, "model.safetensors"))["model.embed_tokens.weight"].float()
M = dict(np.load(os.path.join(D, "test_meta.npz")))
NCTX, K, REPS = 80, 8, 20


def best_of(f, n=3):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return min(ts)


out_path = os.path.join(ROOT, "results", f"exp10e_head_cost_{name}.json")
R = json.load(open(out_path)) if os.path.exists(out_path) else {}
R.update({"model": name, "machine": "cloud CPU child container, 1 thread, not target hardware", "torch": torch.__version__,
          "context_positions": NCTX, "draft_length_timed": K})
R.setdefault("heads", {})
for tag in tags:
    head, ck = load_head(os.path.join(D, f"head_{tag}.pt"), emb)
    feat_names = ck["extra"]["feat_names"]
    Fs = [np.load(os.path.join(D, f"test_{f}.f16.npy"), mmap_mode="r") for f in feat_names]
    a = int(M["start"][0])
    feats = torch.from_numpy(np.stack([f[a:a + NCTX].astype(np.float32) for f in Fs], 1))
    nxt = torch.from_numpy(M["tok_next"][a:a + NCTX].astype(np.int64))
    e = {"config": head.config(), "params": head.n_params(), "mult_adds_per_drafted_token": head.mult_adds_per_drafted_token()}
    run = HeadRunner(head)
    run.add_true(feats, nxt)
    run.draft(K)
    t_full = best_of(lambda: [run.draft(K) for _ in range(REPS)]) / (REPS * K)
    # the output projection alone (full vocabulary, float32, one thread)
    g = torch.randn(head.d_feat)
    t_proj = best_of(lambda: [int((g @ run.Wd.T + run.bd).argmax()) for _ in range(REPS * K)]) / (REPS * K)
    # adding one true position (per emitted token, not per drafted token)
    def add():
        r2 = HeadRunner(head); r2.add_true(feats[:40], nxt[:40])
        t0 = time.perf_counter()
        for i in range(40, NCTX):
            r2.add_true(feats[i:i + 1], nxt[i:i + 1])
        return (time.perf_counter() - t0) / (NCTX - 40)
    t_add = min(add() for _ in range(3))
    e["pytorch_1thread_us"] = {"per_drafted_token_total": t_full * 1e6, "output_projection_argmax_full_vocab": t_proj * 1e6,
                               "body_by_difference": (t_full - t_proj) * 1e6, "per_true_position_added": t_add * 1e6}
    try:
        from draft_head_fast import FastHead
        fh = FastHead(head)
        fh.set_context(feats.numpy(), nxt.numpy())
        ref = run.draft(K)
        got = fh.draft(K)
        e["fast_path_equals_pytorch_tokens"] = bool(ref == got)
        t_fast = best_of(lambda: [fh.draft(K) for _ in range(REPS)]) / (REPS * K)
        t_fast_body = best_of(lambda: [fh.draft(K, tokens=ref) for _ in range(REPS)]) / (REPS * K)
        e["fast_1thread_us"] = {"per_drafted_token_total": t_fast * 1e6, "body_only_tokens_given": t_fast_body * 1e6,
                                "output_projection_by_difference": (t_fast - t_fast_body) * 1e6}
        # cheap output stage of 10g: the head chooses among the 4,096 most frequent answer tokens (+ ~60 prompt tokens)
        import gzip
        Gz = json.load(gzip.open(os.path.join(ROOT, "results", f"exp03_gen_{name}.json.gz"), "rt"))
        fq = np.zeros(emb.shape[0], np.int64)
        for dd in Gz["store"]:
            np.add.at(fq, dd["gen"], 1)
        for nsl in (2048, 4096, 8192):
            sl = np.union1d(np.argsort(-fq)[:nsl], np.unique(Gz["test"][0]["prompt"]))
            fh.set_shortlist(sl); run.set_shortlist(torch.from_numpy(sl))
            assert fh.draft(K) == run.draft(K)
            e[f"shortlist{nsl}_1thread_us"] = {
                "shortlist_size": int(len(sl)),
                "fast_per_drafted_token_total": best_of(lambda: [fh.draft(K) for _ in range(REPS)]) / (REPS * K) * 1e6,
                "pytorch_per_drafted_token_total": best_of(lambda: [run.draft(K) for _ in range(REPS)]) / (REPS * K) * 1e6}
        fh.set_shortlist(None); run.set_shortlist(None)
        # per true position added (per emitted token), numpy path
        def addf():
            fh.reset(); fh.add_true(feats[:40].numpy(), nxt[:40].numpy())
            t0 = time.perf_counter()
            for i in range(40, NCTX):
                fh.add_true(feats[i:i + 1].numpy(), nxt[i:i + 1].numpy())
            return (time.perf_counter() - t0) / (NCTX - 40)
        e["fast_1thread_us"]["per_true_position_added"] = min(addf() for _ in range(3)) * 1e6
    except ImportError:
        pass
    R["heads"][tag] = e
    print(tag, json.dumps(e, indent=1), flush=True)

# the target: one-token pass with a 150-token cache, 1 and 4 threads (c_0 on this machine)
from transformers import AutoModelForCausalLM  # noqa: E402
model = AutoModelForCausalLM.from_pretrained(os.path.join(ROOT, "models", name), dtype=torch.float32).eval()
ids = torch.randint(5, 40000, (1, 150))
R["target_pass_seconds"] = {}
with torch.no_grad():
    for thr in (1, 4):
        torch.set_num_threads(thr)
        res = {}
        for k in (0, 1, 2, 4, 8, 16):
            ts = []
            for _ in range(8):
                base = model(ids, use_cache=True)
                x = torch.randint(5, 40000, (1, 1 + k))
                t0 = time.perf_counter(); o = model(x, past_key_values=base.past_key_values, use_cache=True); o.logits[0, -1].argmax().item()
                ts.append(time.perf_counter() - t0)
            res[str(k)] = float(np.median(ts))
        R["target_pass_seconds"][f"{thr}_threads"] = res
        R.setdefault("alpha_by_k", {})[f"{thr}_threads"] = {str(k): (res[str(k)] / res["0"] - 1) / k for k in (1, 2, 4, 8, 16)}
print(R["target_pass_seconds"], R["alpha_by_k"])
json.dump(R, open(out_path, "w"), indent=1)
