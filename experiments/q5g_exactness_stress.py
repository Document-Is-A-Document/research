"""Task q5: long exactness run of the multi-thread decoder (token-for-token against the single-thread engine).

  python experiments/q5g_exactness_stress.py NAME [conf=spec:chain4:index:lt+s16,...] [seconds=600] [set=clean] [nseq=100000]
                                             [cpus=0,1,2,3] [tag=] [corrupt=0] [machine=...]
Out: results/q5_exactness_stress_NAME[tag].json

Why this exists: the timing harness (q5b) compares every output of every round, about 100,000 sequences per run, and
that was not enough: one sequence in roughly 150,000 came out different (a late parent thread overwrote the
assignment of its child between the child's look at the tag and its read of the tokens; fixed in
implementations/spec_decode.py, where every thread now reports the tokens it computed with and the main thread
checks them). This script decodes ALL distinct prompts of a set (clean = evaluation stories that are not in the
train file) over and over for `seconds` per configuration, with 100 new tokens and with 1 new token (prompt
processing alone), compares every sequence with tiny_infer_fast.generate_escape_fast and records every difference.
The learned table is reset to its warm state before every pass (as q5b does), so every pass starts the same way but
the threads interleave differently every time. `corrupt=n` switches the decoder's fault injection on (every n-th
assignment is computed with one wrong token): the outputs must still be identical.
Counts only; RUN WITH NOTHING ELSE ON THE MACHINE (4 threads spin).
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
if os.environ.get("Q5_SPEC_DECODE_DIR"):                # an older spec_decode.py (e.g. `git show COMMIT:implementations/spec_decode.py`
    sys.path.insert(0, os.environ["Q5_SPEC_DECODE_DIR"])    # saved as spec_decode.py in that directory): the run before the fix
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
import tinystories_common as tc  # noqa: E402
import spec_decode as sd  # noqa: E402
import spec_sim as ss  # noqa: E402

NAME = sys.argv[1]
A = dict(conf="spec:chain4:index:lt+s16,spec:chain4:index:gt+s16,spec:chain4:self0:gt+s16,spec:chain3:index:lt+s16,spec:mixed4:index:lt+s16,spec:chain2:index:gt+s16",
         seconds=600.0, nseq=100000, cpus="0,1,2,3", set="clean", warm_prompts=2000, tag="", corrupt=0, machine="unlabelled", note="")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(v)
torch.set_num_threads(1)
CPUS = [int(c) for c in A["cpus"].split(",")]
os.sched_setaffinity(0, {CPUS[0]})
PROMPT, NEW = 16, 100
meta = json.load(open(os.path.join(ROOT, "results", f"exp06_ts_{NAME}.json")))
W, heads, ew, eb, a, off = ti.load_escape(torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{NAME}.pt"), map_location="cpu"))
m = int(meta["args"]["m"])
SEP = tc.info()["sep_id"]
ev = tc.load_eval().astype(np.int64)
IDX = tc.cached_index(int(meta["index_tokens"]), W[0].shape[0])
FW = tf.prepare(W); E = tf.prepare_index_escape(*IDX); SC = tf.prepare_screen(FW[0]); SC16 = tf.prepare_screen(FW[0], 16)
HD = (ew, np.float32(eb), np.float32(a), off)
flags = json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))
SETS, ALLP, SET_INFO = ss.eval_story_sets(ev, SEP, flags, PROMPT)
prompts = [np.ascontiguousarray(ev[s:s + PROMPT]) for s in SETS[A["set"]][:A["nseq"]]]
REF = {n: [tf.generate_escape_fast(p, n, m, 0, *FW, heads, *HD, *E, *SC)[0] for p in prompts] for n in (NEW, 1)}
_train = np.load(os.path.join(ROOT, "data", "tok", "ts_bpe8k_train.npy"), mmap_mode="r")
warm_tokens = _train[:1_000_000].astype(np.int64)
wp, _ = ss.training_prompts(_train, int(meta["index_tokens"]), SEP, A["warm_prompts"], ALLP, PROMPT)
warm_seqs = [tf.generate_escape_fast(p, NEW, m, 0, *FW, heads, *HD, *E, *SC16)[0] for p in wp]
out_path = os.path.join(ROOT, "results", f"q5_exactness_stress_{NAME}{A['tag']}.json")
R = {"name": NAME, "d": int(W[0].shape[1]), "L": int(W[4].shape[0]), "prompt_set": A["set"], "distinct_prompts": len(prompts),
     "new_tokens": [NEW, 1], "seconds_per_configuration": A["seconds"], "fault_injection_every": A["corrupt"], "machine": A["machine"],
     "reference": "tiny_infer_fast.generate_escape_fast (int8 screen), exact greedy",
     "decoder_file": os.path.abspath(sd.__file__), "decoder_note": A["note"], "configs": {}}
first = None
for name in A["conf"].split(","):
    parts = name.split(":")
    sch, pr = parts[1], parts[2]
    var = set(parts[3].split("+")) if len(parts) > 3 else set()
    lt = next((v for v in var if v.startswith("lt")), None)
    kw = dict(par_tail="serialtail" not in var, pipeline_prompt="noprompt" not in var, guess_bits=18 if ("gt" in var or lt) else 0,
              screen_bits=16 if "s16" in var else 8, guess_orders=(1 if lt == "lt1" else 3) if lt else 1, learn=bool(lt) and lt != "ltfrozen",
              **({"debug_corrupt_every": A["corrupt"]} if A["corrupt"] else {}))
    dec = sd.SpecDecoder(W, heads, ew, eb, a, off, IDX, m=m, scheme=sch, predictor=pr, cpus=CPUS, like=first, **kw)
    first = first or dec
    if "gt" in var or (lt and lt != "ltcold"):
        dec.warm_guess_table(warm_tokens)
    if lt and lt != "ltcold":
        dec.learn_from_sequences(warm_seqs, PROMPT)
    t0 = time.time(); passes = nseq = ntok = 0
    bad = []
    with dec:
        dec.generate(prompts[0], NEW)
        dec.reset_stats()
        while time.time() - t0 < A["seconds"]:
            for n in (NEW, 1):
                if dec.cfg[sd.G_GBITS]:
                    dec.reset_guess_table()
                for i, p in enumerate(prompts):
                    o = dec.generate(p, n)[0]
                    nseq += 1; ntok += n
                    if not np.array_equal(o, REF[n][i]):
                        k = int(np.flatnonzero(o != REF[n][i])[0])
                        bad.append({"pass": passes, "new_tokens": n, "prompt": i, "first_different_position": k, "tokens_different": int((o != REF[n][i]).sum()),
                                    "got": int(o[k]), "want": int(REF[n][i][k])})
                        print("MISMATCH", name, bad[-1], flush=True)
            passes += 1
        st = dec.stats()
    R["configs"][name] = {"threads": dec.n, "passes_over_the_prompts": passes, "sequences_compared": nseq, "new_tokens_compared": ntok,
                          "sequences_different": len(bad), "differences": bad[:50], "seconds": time.time() - t0,
                          "positions_per_cycle": st["positions_per_cycle"], "cycles": st["cycles"],
                          "accepted_speculative_steps": st["accepted_speculative_steps"],
                          "results_rejected_assumed_tokens_not_the_committed_ones": st.get("results_rejected_assumed_tokens_not_the_committed_ones"),
                          "giveups_child_not_started": st["giveups_child_not_started"]}
    print(name, {k: v for k, v in R["configs"][name].items() if k != "differences"}, flush=True)
    R["all_identical"] = all(v["sequences_different"] == 0 for v in R["configs"].values())
    R["sequences_compared_total"] = sum(v["sequences_compared"] for v in R["configs"].values())
    json.dump(R, open(out_path, "w"), indent=1)
print("all identical:", R["all_identical"], "sequences:", R["sequences_compared_total"], flush=True)
