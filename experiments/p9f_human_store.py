"""p9 extra: does adding the human answers to the draft store help tree speculation? (M15: it adds nothing to the chain.)

Stores: the model's own answers; own + human answers pooled into one store; human answers alone. Rank statistics on
all 300 test prompts and bf2 trees, cross-fitted between the two halves. Token/pass counts only.

  python experiments/p9f_human_store.py [model_name]
Out: results/p9f_human_store_<model>.json
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p9_common import ROOT, MAX_N, N_FIT_FROM, SUFFIX, load, store_tokens, dump, td     # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "SmolLM2-135M-Instruct"
G = load(name)
test, EOS, MAX_NEW = G["test"], G["eos"], G["max_new"]
A, B = test[N_FIT_FROM:], test[:N_FIT_FROM]
seq_self, seq_hum = store_tokens(G, "gen"), store_tokens(G, "human")
t0 = time.time()
R = {"model": name, **G["store_info"], "note": "token/pass counts only; hardware-independent; bf2 trees cross-fitted over the two halves", "stores": {}}
for nm, seq in (("self", seq_self), ("self+human pooled", np.concatenate([seq_self, seq_hum])), ("human", seq_hum)):
    S = td.RankedStore(seq, G["sep"], max_n=MAX_N)
    d = td.TreeDrafter(S, eos=EOS)
    r = np.concatenate(td.teacher_forced(d, test))[:, 0]
    o = {"store_tokens": int(len(seq)), "p_rank1": float((r == 0).mean()), "p_rank_le4": float(((r >= 0) & (r < 4)).mean()),
         "p_rank_le16": float((r >= 0).mean()), "tokens_per_pass_bf2": {}}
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
dump(R, os.path.join(ROOT, "results", f"p9f_human_store_{name}{SUFFIX}.json"))
