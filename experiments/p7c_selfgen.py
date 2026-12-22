"""p7c: the targets' own greedy outputs on TRAIN-file prompts: material for the self-output suffix store (drafter c)
and for training the tiny model for agreement with the target (drafter e).

  python experiments/p7c_selfgen.py MODEL N_PROMPTS [start=2.6e8 batch=64 threads=4 tag=]
          tag=_x: write data/p7/selfgen_<MODEL>_x.npz, starting from the finished selfgen_<MODEL>.npz (same prompt order),
          so that a larger set can be generated without touching the one in use.
Prompts : the first 16 tokens of train-file stories that begin at or after position `start` of the compact train stream
          (i.e. after the tiny model's index [0, 2e8) and its gradient region [2e8, 2.6e8)), in stream order; the same
          prompts for every target. Fed as EOT NL + 16 tokens, greedy, <= 128 new tokens, stop after EOT.
Decoding: HF generate() in batches (p7a checks that batched and single-stream outputs agree on the test prompts; a rare
          rounding difference would not matter here: this is store / training material, not a reference).
Out     : data/p7/selfgen_<MODEL>.npz   docs uint16 [N, 16+128] compact ids (prompt + output), padded with 65535;
                                        lens = 16 + number of generated tokens; ended = 1 if the output ends with EOT
          results/p7_selfgen_<MODEL>.json  counts and wall-clock
A run can be extended: prompts already generated are kept.
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import p7_common as pc  # noqa: E402

MODEL, N = sys.argv[1], int(float(sys.argv[2]))
A = dict(start=2.6e8, batch=64, threads=4, tag="")
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1)
    A[k] = v if k == "tag" else type(A[k])(float(v))
torch.set_num_threads(int(A["threads"]))
cmap, inv = pc.compact_maps()
PAD, W = 65535, pc.PROMPT + pc.MAX_NEW


def train_prompts(n, start):
    """compact ids of the first 16 tokens of the first n stories (>= 16 tokens) starting at stream position >= start."""
    tr = np.load(os.path.join(ROOT, "data", "tok", "ts_gpt2c_train.npy"), mmap_mode="r")
    out, pos, chunk = [], int(start), 4_000_000
    carry = None
    while len(out) < n and pos < len(tr):
        a = np.asarray(tr[pos:pos + chunk]).astype(np.int64)
        seps = np.flatnonzero(a == 0)
        for s, e in zip(seps[:-1], seps[1:]):
            if e - s - 1 >= pc.PROMPT:
                out.append(a[s + 1:s + 1 + pc.PROMPT])
                if len(out) == n:
                    break
        pos += int(seps[-1]) if len(seps) > 1 else chunk          # restart at the last separator seen
    return np.stack(out)


out_npz = os.path.join(ROOT, "data", "p7", f"selfgen_{MODEL}{A['tag']}.npz")
os.makedirs(os.path.dirname(out_npz), exist_ok=True)
base_npz = os.path.join(ROOT, "data", "p7", f"selfgen_{MODEL}.npz")
if A["tag"] and not os.path.exists(out_npz) and os.path.exists(base_npz):     # an extension starts from the finished base set
    import shutil
    shutil.copyfile(base_npz, out_npz)
P = train_prompts(N, A["start"])
docs = np.full((N, W), PAD, dtype=np.uint16); lens = np.zeros(N, dtype=np.int32); ended = np.zeros(N, dtype=np.int8)
done = 0
if os.path.exists(out_npz):
    z = np.load(out_npz)
    done = min(N, len(z["lens"]))
    assert (z["docs"][:done, :pc.PROMPT] == P[:done]).all(), "existing file was generated from other prompts"
    docs[:done], lens[:done], ended[:done] = z["docs"][:done], z["lens"][:done], z["ended"][:done]
model = pc.load_target(MODEL)
B = int(A["batch"])
t0 = time.time(); new_tokens = 0; unk = 0
with torch.no_grad():
    for b in range(done, N, B):
        pr = P[b:b + B]
        x = torch.tensor(np.concatenate([np.tile([pc.EOT, pc.NL], (len(pr), 1)), cmap[pr]], 1))
        o = model.generate(x, attention_mask=torch.ones_like(x), do_sample=False, max_new_tokens=pc.MAX_NEW, use_cache=True,
                           pad_token_id=pc.EOT)[:, x.shape[1]:].numpy()
        for r in range(len(pr)):
            row = o[r]
            e = np.flatnonzero(row == pc.EOT)
            if len(e):
                row = row[:e[0] + 1]; ended[b + r] = 1
            c = inv[row]
            unk += int((c == 1).sum())
            docs[b + r, :pc.PROMPT] = pr[r]; docs[b + r, pc.PROMPT:pc.PROMPT + len(c)] = c
            lens[b + r] = pc.PROMPT + len(c); new_tokens += len(c)
        if (b // B) % 20 == 0 or b + B >= N:
            np.savez(out_npz + ".tmp.npz", docs=docs[:b + len(pr)], lens=lens[:b + len(pr)], ended=ended[:b + len(pr)])
            os.replace(out_npz + ".tmp.npz", out_npz)                  # atomic: a killed run can always be resumed
            print(b + len(pr), "prompts", new_tokens, "tokens", round(time.time() - t0), "s", f"{new_tokens / (time.time() - t0):.0f} tok/s", flush=True)
el = time.time() - t0
R = {"model": f"roneneldan/TinyStories-{MODEL}", "prompts": N, "prompt_start_stream_position": int(A["start"]),
     "generated_tokens_total": int((lens - pc.PROMPT).sum()), "outputs_ended_with_eot": int(ended.sum()),
     "output_tokens_outside_compact_vocab": unk, "batch": B, "threads": int(A["threads"]),
     "generated_this_run": {"prompts": N - done, "tokens": new_tokens, "seconds": el, "tokens_per_s": new_tokens / max(el, 1e-9)},
     "machine": "cloud CPU child container (4 vCPU), not target hardware; batched generation, not a decoding-speed measurement"}
json.dump(R, open(os.path.join(ROOT, "results", f"p7_selfgen_{MODEL}{A['tag']}.json"), "w"), indent=1)
print(R, flush=True)
