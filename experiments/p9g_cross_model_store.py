"""p9 extra: can the answers of the SMALLER model serve as the draft store of the larger one?

Test model: SmolLM2-360M-Instruct (same 300 test prompts, same tokenizer as the 135M). Stores: its own answers to its
4,999 store prompts; the 135M model's answers to the same prompts (matched); the 135M's answers to all its 7,712 store
prompts; own + all 135M answers pooled. All store prompts are disjoint from the test prompts. Rank statistics, the M19
chain (k = 16) and bf2 trees cross-fitted between the two halves of the test prompts. Token/pass counts only.

  python experiments/p9g_cross_model_store.py
Out: results/p9g_cross_model_store.json
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p9_common import ROOT, TAIL, MAX_N, N_FIT_FROM, SUFFIX, load, dump, td     # noqa: E402
from suffix_store import SuffixStore                                     # noqa: E402

big, small = load("SmolLM2-360M-Instruct"), load("SmolLM2-135M-Instruct")
assert big["vocab"] == small["vocab"] and [t["row"] for t in big["test"]] == [t["row"] for t in small["test"]]
test, EOS, MAX_NEW, SEP = big["test"], big["eos"], big["max_new"], big["sep"]
A, B = test[N_FIT_FROM:], test[:N_FIT_FROM]
test_rows = {t["row"] for t in test}
big_rows = {d["row"] for d in big["store"]}
assert not (test_rows & big_rows) and not (test_rows & {d["row"] for d in small["store"]})
test_prompts = {tuple(t["prompt"]) for t in test}                       # with the de-duplicated store no store prompt equals a test prompt
if SUFFIX == "":
    assert not any(tuple(d["prompt"]) in test_prompts for d in big["store"] + small["store"])


def seq_of(docs):
    s = []
    for d in docs:
        s += d["prompt"][-TAIL:] + d["gen"] + [SEP]
    return np.asarray(s, dtype=np.int64)


matched = [d for d in small["store"] if d["row"] in big_rows]
stores = {"own answers (360M)": seq_of(big["store"]),
          "135M answers, same prompts": seq_of(matched),
          "135M answers, all its store prompts": seq_of(small["store"]),
          "own + all 135M answers pooled": np.concatenate([seq_of(big["store"]), seq_of(small["store"])])}
t0 = time.time()
R = {"test_model": "SmolLM2-360M-Instruct", "store_info_360M": big["store_info"], "store_info_135M": small["store_info"], "n_test": len(test), "test_tokens": sum(len(t["gen"]) for t in test),
     "matched_prompts": len(matched), "note": "token/pass counts only; hardware-independent; bf2 trees cross-fitted over the two halves",
     "stores": {}}
for nm, seq in stores.items():
    S, SL = td.RankedStore(seq, SEP, max_n=MAX_N), SuffixStore(seq, SEP, max_n=MAX_N)
    d = td.TreeDrafter(S, eos=EOS)
    r = np.concatenate(td.teacher_forced(d, test))[:, 0]
    o = {"store_tokens": int(len(seq)), "p_rank1": float((r == 0).mean()), "p_rank_le4": float(((r >= 0) & (r < 4)).mean()),
         "p_rank_le16": float((r >= 0).mean())}
    dl = td.TreeDrafter(None, {"kind": "legacy", "N": 16}, eos=EOS, legacy={"store": SL, "ctx": True})
    rep = td.replay(dl, test, MAX_NEW)
    o["tokens_per_pass_legacy_chain16"] = sum(x[0] for x in rep) / sum(x[1] for x in rep)
    tot = {}
    for ev, fit in ((B, A), (A, B)):
        tabs = td.fit_tables(td.teacher_forced(d, fit))
        for N in (16, 64, 256):
            d.set_policy({"kind": "bestfirst", "table": tabs[2], "key_mode": 2, "N": N})
            rep = td.replay(d, ev, MAX_NEW)
            a = tot.setdefault(N, [0, 0]); a[0] += sum(x[0] for x in rep); a[1] += sum(x[1] for x in rep)
    o["tokens_per_pass_bf2"] = {str(N): v[0] / v[1] for N, v in tot.items()}
    R["stores"][nm] = o
    print(nm, o, flush=True)
R["seconds"] = time.time() - t0
dump(R, os.path.join(ROOT, "results", f"p9g_cross_model_store{SUFFIX}.json"))
