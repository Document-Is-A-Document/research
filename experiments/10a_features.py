"""EXP-10a (worker p10): hidden-state features of a SmolLM2 chat model along its own greedy answers.

For every store / test prompt of results/exp03_gen_<model>.json.gz the model is run teacher-forced over
(prompt + its stored greedy answer). For the last TAIL prompt positions and every answer position we save
  final : the hidden state that enters the output projection (output of the final RMSNorm)   float16
  pen   : the output of the second-to-last block (= input of the last block)                 float16
plus, per saved position: the input token, the next token of the stored sequence (-1 if none), the argmax
of lm_head(final) computed in float32 and again from the float16-rounded feature, and the top-16 tokens
and logits (float16) of the target (used as hard negatives / soft labels by the draft-head trainer).

Convention: saved position i of a document holds the state at sequence position s0 + i; the state at
sequence position len(prompt) - 1 + t is the one whose argmax is the answer token y[t].

  python experiments/10a_features.py [model_name] [split: test|test_batched|store|store_all|store_human] [token budget per batch] [machine]

Extra splits for the data-scaling runs of the head (final state only):
  store_all   : every position of (prompt + own answer) of the store prompts, i.e. also the target's states on the
                human-written prompt text (labels = the target's argmax there)
  store_human : (prompt + the HUMAN answer of Dolly) teacher-forced; the answer positions and a 16-token prompt tail

Out: data/p10/<model>/<split>_{final,pen}.f16, <split>_meta.npz ; results/exp10a_features_<model>_<split>.json
The check asked for in the task: how often argmax(lm_head(final)) differs from the stored greedy token
(test answers were generated one stream at a time with a KV cache; store answers in left-padded batches).
"""
import gzip, json, os, sys, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
name = sys.argv[1] if len(sys.argv) > 1 else "SmolLM2-135M-Instruct"
split = sys.argv[2] if len(sys.argv) > 2 else "test"
budget = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
machine = sys.argv[4] if len(sys.argv) > 4 else "cloud CPU child container, not target hardware"
TAIL, TOPK = (10 ** 9 if split == "store_all" else 16), 16
src = "test" if split.startswith("test") else "store"
batched = split != "test"
FIELD = "human" if split == "store_human" else "gen"
SAVE_PEN = split in ("test", "test_batched", "store") and os.environ.get("P10_NO_PEN", "0") != "1"

G = json.load(gzip.open(os.path.join(ROOT, "results", f"exp03_gen_{name}.json.gz"), "rt"))
docs = [{"prompt": x["prompt"], "gen": x[FIELD], "row": x["row"]} for x in G[src]]
out_dir = os.path.join(ROOT, "data", "p10", name)
os.makedirs(out_dir, exist_ok=True)
model = AutoModelForCausalLM.from_pretrained(os.path.join(ROOT, "models", name), dtype=torch.float32).eval()
d = model.config.hidden_size
W = model.lm_head.weight.detach()

s0 = np.array([max(0, len(x["prompt"]) - TAIL) for x in docs])
npos = np.array([len(x["prompt"]) + len(x["gen"]) - a for x, a in zip(docs, s0)])
start = np.concatenate([[0], np.cumsum(npos)])
N = int(start[-1])
print(name, split, "docs", len(docs), "saved positions", N, "threads", torch.get_num_threads(), flush=True)
F_final = np.lib.format.open_memmap(os.path.join(out_dir, f"{split}_final.f16.npy"), mode="w+", dtype=np.float16, shape=(N, d))
F_pen = np.lib.format.open_memmap(os.path.join(out_dir, f"{split}_pen.f16.npy"), mode="w+", dtype=np.float16, shape=(N, d)) if SAVE_PEN else None
tok_in = np.zeros(N, np.int32); tok_next = np.full(N, -1, np.int32)
amax = np.zeros(N, np.int32); amax16 = np.zeros(N, np.int32)
top_ids = np.zeros((N, TOPK), np.int32); top_logit = np.zeros((N, TOPK), np.float16)
is_ans = np.zeros(N, bool)                   # the state at this position predicts an answer token

grab = {}
model.model.layers[-1].register_forward_pre_hook(lambda m, a, k: grab.__setitem__("pen", (a[0] if a else k["hidden_states"]).detach()),
                                                 with_kwargs=True)
model.model.norm.register_forward_hook(lambda m, a, o: grab.__setitem__("final", o.detach()))

if batched:
    order = sorted(range(len(docs)), key=lambda j: len(docs[j]["prompt"]) + len(docs[j]["gen"]))
    batches, cur, cur_max = [], [], 0
    for j in order:
        L = len(docs[j]["prompt"]) + len(docs[j]["gen"])
        if cur and max(cur_max, L) * (len(cur) + 1) > budget:
            batches.append(cur); cur, cur_max = [], 0
        cur.append(j); cur_max = max(cur_max, L)
    batches.append(cur)
else:
    batches = [[j] for j in range(len(docs))]

t0 = time.time(); done_pos = 0; fwd_tokens = 0
with torch.inference_mode():
    for bi, b in enumerate(batches):
        seqs = [docs[j]["prompt"] + docs[j]["gen"] for j in b]
        S = max(len(s) for s in seqs)
        ids = torch.full((len(b), S), G["eos"], dtype=torch.long)
        att = torch.zeros((len(b), S), dtype=torch.long)
        for r, s in enumerate(seqs):
            ids[r, :len(s)] = torch.tensor(s); att[r, :len(s)] = 1
        model.model(input_ids=ids, attention_mask=att)
        fwd_tokens += int(att.sum())
        fin, pen = grab["final"], grab["pen"]
        chunks_f, chunks_p = [], []
        for r, j in enumerate(b):
            a, n = int(s0[j]), int(npos[j])
            lo = int(start[j])
            chunks_f.append(fin[r, a:a + n]); chunks_p.append(pen[r, a:a + n])
            seq = seqs[r]
            tok_in[lo:lo + n] = seq[a:a + n]
            tok_next[lo:lo + n - 1] = seq[a + 1:a + n]
            P = len(docs[j]["prompt"])
            is_ans[lo + (P - 1 - a):lo + n - 1] = True
        f = torch.cat(chunks_f); p = torch.cat(chunks_p)
        f16 = f.to(torch.float16)
        pos = np.concatenate([np.arange(start[j], start[j] + npos[j]) for j in b])
        F_final[pos] = f16.numpy()
        if SAVE_PEN:
            F_pen[pos] = p.to(torch.float16).numpy()
        for c in range(0, len(pos), 2048):
            lg = f[c:c + 2048] @ W.T
            tv, ti = torch.topk(lg, TOPK, dim=-1)
            pp = pos[c:c + 2048]
            amax[pp] = ti[:, 0].numpy(); top_ids[pp] = ti.numpy(); top_logit[pp] = tv.to(torch.float16).numpy()
            amax16[pp] = (f16[c:c + 2048].float() @ W.T).argmax(-1).numpy()
        done_pos += len(pos)
        if bi % 20 == 0:
            el = time.time() - t0
            print(f"batch {bi}/{len(batches)} positions {done_pos}/{N} fwd tok/s {fwd_tokens / el:.0f} {el:.0f}s", flush=True)
F_final.flush()
if SAVE_PEN:
    F_pen.flush()
np.savez(os.path.join(out_dir, f"{split}_meta.npz"), start=start, s0=s0, npos=npos,
         prompt_len=np.array([len(x["prompt"]) for x in docs]), gen_len=np.array([len(x["gen"]) for x in docs]),
         row=np.array([x["row"] for x in docs]), tok_in=tok_in, tok_next=tok_next, amax=amax, amax16=amax16,
         top_ids=top_ids, top_logit=top_logit, is_ans=is_ans)

m = is_ans
mis = (amax[m] != tok_next[m]); mis16 = (amax16[m] != tok_next[m])
margin = (top_logit[m, 0].astype(np.float32) - top_logit[m, 1].astype(np.float32))
# a mismatch inside a document makes later positions of that document conditional on a token the target would not
# have produced in this numerical path; count documents with at least one mismatch too
doc_mis = 0
for j in range(len(docs)):
    sl = slice(int(start[j]), int(start[j + 1]))
    doc_mis += int(((amax[sl] != tok_next[sl]) & is_ans[sl]).any())
R = {"model": name, "split": split, "machine": machine, "threads": torch.get_num_threads(), "torch": torch.__version__,
     "batched": batched, "token_budget_per_batch": budget if batched else None, "docs": len(docs), "saved_positions": N,
     "answer_positions": int(m.sum()), "forward_tokens": fwd_tokens, "seconds": time.time() - t0,
     "argmax_mismatch_fp32": int(mis.sum()), "argmax_mismatch_rate_fp32": float(mis.mean()),
     "argmax_mismatch_fp16_feature": int(mis16.sum()), "argmax_mismatch_rate_fp16_feature": float(mis16.mean()),
     "fp16_vs_fp32_argmax_flips": int((amax[m] != amax16[m]).sum()),
     "docs_with_a_mismatch": doc_mis,
     "top1_top2_logit_margin_at_mismatches": [float(x) for x in np.sort(margin[mis])[:50]],
     "median_margin_all": float(np.median(margin)),
     "feature_rms_final": float(np.sqrt((F_final[:20000].astype(np.float32) ** 2).mean())),
     "feature_rms_pen": float(np.sqrt((F_pen[:20000].astype(np.float32) ** 2).mean())) if SAVE_PEN else None,
     "note": "for store_human the 'mismatch' is simply how often the target's argmax differs from the human token" if FIELD == "human" else ""}
json.dump(R, open(os.path.join(ROOT, "results", f"exp10a_features_{name}_{split}.json"), "w"), indent=1)
print({k: v for k, v in R.items() if k != "top1_top2_logit_margin_at_mismatches"})
