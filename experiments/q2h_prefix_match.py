"""EXP-q2h (worker q2): a top-1 measure that can be compared ACROSS tokenizers: how many bytes of the true text
does one greedy decoding step get right?

Token-level top-1 accuracy is not comparable between vocabularies (a 13-byte token is harder to hit than a 4-byte
one). For every evaluation position (teacher-forced, same windows as q2c) the model's greedy token is compared with
the TRUE TEXT that follows (the rest of the story), whatever its tokenisation:
  matched_bytes   length of the common prefix of the greedy token's bytes and the true continuation
  text_correct    the whole greedy token is a prefix of the true continuation (it may be a different token than the
                  canonical one: a shorter or longer piece of the same text)
  an end-of-story marker counts as correct iff the story ends there (0 bytes).
"matched bytes per step" times steps per second is the rate at which a greedy decoder would be reproducing held-out
text; it is a teacher-forced quantity (the context is always the true text).

  python experiments/q2h_prefix_match.py RUN [threads=2]         Out: results/expq2_prefix_<RUN>.json
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
RUN = sys.argv[1]
A = dict(threads=2)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = int(float(v))
os.environ.setdefault("NUMBA_NUM_THREADS", str(A["threads"]))
import numba  # noqa: E402
import bigvocab as bv  # noqa: E402
import q2_common as qc  # noqa: E402
from escape_lm import Head  # noqa: E402

torch.set_num_threads(A["threads"])
meta = json.load(open(os.path.join(ROOT, "results", f"expq2_run_{RUN}.json")))
a = meta["args"]
tok, d, L, T, m, order = a["tok"], int(a["d"]), int(a["L"]), int(a["T"]), int(a["m"]), int(a["order"])
MT = qc.meta(tok)
V, SEP = MT["vocab"], MT["sep_id"]
IDX = bv.load_index(qc.index_dir(tok, order))
if a["tail"] == "count":
    model = bv.TailHeadN(V, d, L, T, m, IDX, bv.load_tail(qc.tail_dir(tok, int(a.get("tailK", 129))))).eval()
elif a["tail"] == "class":
    import class_tail as ct
    NC = int(a.get("C", 0)) or 1 << int(math.ceil(math.log2(math.sqrt(V))))
    model = ct.ClassTailHead(V, d, L, T, m, IDX, ct.make_classes(np.bincount(qc.stream(tok, "index", mmap=True), minlength=V), NC)).eval()
else:
    model = Head(V, d, L, T, m, bv.as_ref_layout(IDX), 0, True).eval()
model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"q2_{RUN}.pt"), map_location="cpu"))
ev = qc.stream(tok, "eval").astype(np.int64)
tb = qc.token_bytes(tok)
flat = np.frombuffer(b"".join(tb), dtype=np.uint8)
toff = np.concatenate([[0], np.cumsum([len(b) for b in tb])]).astype(np.int64)        # bytes of token i: flat[toff[i]:toff[i+1]]
txt = np.frombuffer(b"".join(tb[int(i)] for i in ev), dtype=np.uint8)                 # the evaluation text, separators removed
poff = np.concatenate([[0], np.cumsum(toff[ev + 1] - toff[ev])]).astype(np.int64)     # byte offset of position i of ev in txt
# end (byte offset) of the story that contains each position
seps = np.flatnonzero(ev == SEP)
story_end = poff[seps[np.searchsorted(seps, np.arange(len(ev)), "left").clip(max=len(seps) - 1)]]


@numba.njit(cache=True)
def match(pred, tgt_pos, ev, SEP, flat, toff, txt, poff, story_end):
    """pred[i]: greedy token for the target at stream position tgt_pos[i]. Returns matched bytes and text-correct flag."""
    n = len(pred)
    mb = np.zeros(n, dtype=np.int64); ok = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        p, t = pred[i], tgt_pos[i]
        if p == SEP:
            ok[i] = ev[t] == SEP
            continue
        if ev[t] == SEP:
            continue
        a, b = toff[p], toff[p + 1]
        s, e = poff[t], story_end[t]
        k = 0
        while a + k < b and s + k < e and flat[a + k] == txt[s + k]:
            k += 1
        mb[i] = k
        ok[i] = (a + k == b)
    return mb, ok


arr = torch.from_numpy(ev)
n = len(ev) - 1
half = T // 2
starts = list(range(0, n - T + 1, half))
covered = starts[-1] + T
lo_of = {s: (0 if s == 0 else half) for s in starts}
if covered < n:
    starts.append(n - T); lo_of[n - T] = covered - (n - T)
ex = np.zeros(n, dtype=np.int64); ho = np.zeros(n, dtype=np.int64)
t0 = time.time()
with torch.no_grad():
    for b in range(0, len(starts), 128):
        st = starts[b:b + 128]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        if a["tail"] == "count":
            r = model.logp(x, y); et, ht = r["exact_tok"], r["head_tok"]
        elif a["tail"] == "class":
            r = model.greedy(x); et, ht = r["exact_tok"], r["head_tok"]
        else:
            _, _, _, ht, et, _ = model.logp(x, y)
        for i, s in enumerate(st):
            lo = lo_of[s]
            ex[s + lo:s + T] = et[i, lo:].numpy(); ho[s + lo:s + T] = ht[i, lo:].numpy()
tgt_pos = np.arange(1, n + 1)
tl = (toff[1:] - toff[:-1]).astype(np.float64)
R = {"run": RUN, "tok": tok, "vocab": V, "positions": int(n), "bytes_per_token_true": float(tl[ev[1:]].sum() / (ev[1:] != SEP).sum())}
story = np.cumsum(ev[:-1] == SEP) - 1                         # story of every target (its end marker included)
nst = int(story.max()) + 1
dupf = os.path.join(ROOT, "results", "expq2_eval_duplicates.json")
dup = np.array(json.load(open(dupf))["copy_of_index_text_story"]) if os.path.exists(dupf) else None
for name, pred in (("exact_greedy", ex), ("head_only_greedy", ho)):
    mb, ok = match(pred, tgt_pos, ev, SEP, flat, toff, txt, poff, story_end)
    same = pred == ev[1:]
    R[name] = {"matched_bytes_per_step": float(mb.mean()), "greedy_token_bytes_per_step": float(tl[pred].mean()),
               "token_top1": float(same.mean()), "text_correct_steps": float(ok.mean()),
               "text_correct_but_different_token": float((ok & ~same).mean()),
               "bytes_in_text_correct_tokens_per_step": float((tl[pred] * ok).mean()),
               "matched_bytes_per_step_when_token_wrong": float(mb[~same].mean())}
    if dup is not None and len(dup) == nst:                   # the same, on the stories that are / are not verbatim copies
        dpos = dup[story]
        R[name].update(matched_bytes_per_step_not_copies=float(mb[~dpos].mean()), matched_bytes_per_step_copies=float(mb[dpos].mean()),
                       token_top1_not_copies=float(same[~dpos].mean()), token_top1_copies=float(same[dpos].mean()),
                       text_correct_steps_not_copies=float(ok[~dpos].mean()), text_correct_steps_copies=float(ok[dpos].mean()))
    print(name, R[name], flush=True)
R["seconds"] = time.time() - t0
json.dump(R, open(os.path.join(ROOT, "results", f"expq2_prefix_{RUN}.json"), "w"), indent=1)
