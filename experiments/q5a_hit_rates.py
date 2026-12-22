"""Task q5, step 1 (no threads): how often is the model's exact greedy token known BEFORE the network runs?

  python experiments/q5a_hit_rates.py NAME [pred=NAME0] [nseq=200] [tag=_x] [warm_prompts=2000] [machine=...]
In : data/ckpt/ts_NAME.pt + results/exp06_ts_NAME.json (two-level model of 06d); optionally the same for NAME0, a
     two-level model WITHOUT transformer layers (L=0) used as the cheap predictor ("zero-layer head")
Out: results/q5_hit_rates_NAME[tag].json

Protocol of 06e: the prompt is the separator plus the first 15 tokens of an evaluation story (stories of >= 40
tokens), 100 new tokens, exact greedy decoding (tail on demand), fast engine.
PROMPT SETS (DATA CONTAMINATION NOTICE, experiments/tasks/COMMON.md): 602 of the 1,891 evaluation stories are
verbatim in the train file, hence in the n-gram index. results/tinystories_eval_v1_flags.json flags them. Sets:
  clean      stories not in the train file (dup = 0): THE HEADLINE, also copied to the top level of the output
  strict     clean and not sharing the first 120 normalised characters with a train story (near = 0)
  memorised  stories that are verbatim in the train file (dup = 1): reported beside the others, labelled as such
In every set the first `nseq` DISTINCT prompts are used (21% of the clean stories begin with the same 16 tokens as
an earlier one), and the training prompts that fill the learned table exclude every evaluation prompt.
Measured at every generated position t (the token after t is the engine's exact choice):
  * where that token sits in the index's short list (1st, 2nd, 3rd, ..., not in the list = tail token);
  * its rank among the guesses of each cheap predictor (all computed from the tokens up to t only):
      index  the order of the short list (longest context first, by count): free
      prior  the model's count-prior term alone, a*log share + offset[order]
      self0  the model's own head applied to LayerNorm(embedding + position), i.e. with the layers skipped
      last*  the "last choice" predictor: what the model itself chose the last time the same 3 (5, 8) tokens
             preceded; the decoder's learned guess table replayed (greedy continuations only; see learned_table)
      L0     a separately trained zero-layer two-level model (if pred= is given); L0m16 / L0m8 / L0m4: the same
             ranking only the first 16 / 8 / 4 candidates of the short list (cheaper)
  * the same on REAL text (teacher-forced over the first 116 tokens of the same stories): what the model would
    choose after the true prefix, against the predictors.
From the ranks: tokens committed per cycle of each speculation scheme (spec_sim.simulate; a function of the tokens
alone = the speed-up if a cycle cost exactly one single-thread step) and the closed form for independent guesses.
Everything here is hardware-independent (counts), measured on this model and these prompts only.
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
import tinystories_common as tc  # noqa: E402
import spec_decode as sd  # noqa: E402
import spec_sim as ss  # noqa: E402

NAME = sys.argv[1]
A = dict(pred="", nseq=200, machine="unlabelled", R=4, warm_prompts=2000, tag="")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(v)
torch.set_num_threads(1)
PROMPT, NEW, R = 16, 100, int(A["R"])
SCHEMES = ["chain2", "chain3", "chain4", "wide3", "wide4", "mixed4", "fork4",
           ("chain6", [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]), ("chain8", [(i, 0) for i in range(7)])]


def load(name):
    meta = json.load(open(os.path.join(ROOT, "results", f"exp06_ts_{name}.json")))
    state = torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{name}.pt"), map_location="cpu")
    return meta, ti.load_escape(state)


meta, (W, heads, ew, eb, a, off) = load(NAME)
m = int(meta["args"]["m"])
inf = tc.info()
SEP = inf["sep_id"]
ev = tc.load_eval().astype(np.int64)
IDX = tc.cached_index(int(meta["index_tokens"]), W[0].shape[0])
FW = tf.prepare(W); E = tf.prepare_index_escape(*IDX); SC = tf.prepare_screen(FW[0])
HD = (ew, np.float32(eb), np.float32(a), off)
flags = json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))
SETS, ALL_PROMPTS, SET_INFO = ss.eval_story_sets(ev, SEP, flags, 16)
own = (FW[0], FW[2], FW[13], FW[14], HD[2], HD[3])
PRED = {"index": (0, own, 0), "prior": (3, own, 0), "self0": (1, own, 0)}
if A["pred"]:
    meta0, (W0, _, _, _, a0, off0) = load(A["pred"])
    assert W0[4].shape[0] == 0, "pred= must name a model without transformer layers"
    pr0 = (W0[0], W0[1], W0[12], W0[13], np.float32(a0), off0)
    PRED["L0"] = (1, pr0, 0)
    PRED["L0m16"] = (1, pr0, 16)            # the zero-layer head ranking only the first 16 / 8 / 4 index candidates
    PRED["L0m8"] = (1, pr0, 8)
    PRED["L0m4"] = (1, pr0, 4)

t0 = time.time()
R_ = {"name": NAME, "args": A, "m": m, "d": int(W[0].shape[1]), "L": int(W[4].shape[0]), "prompt_tokens": PROMPT, "new_tokens": NEW,
      "eval_bits_per_byte_content_ALL_STORIES_CONTAMINATED": meta.get("eval", {}).get("bits_per_byte_content"),
      "prompt_sets": SET_INFO,
      "training_finished": "eval" in meta,
      "predictor_model": ({"name": A["pred"], "d": int(W0[0].shape[1]),
                           "eval_bits_per_byte_content": meta0.get("eval", {}).get("bits_per_byte_content"),
                           "top1_head_only_content": meta0.get("eval", {}).get("top1_acc_head_only_greedy_content")} if A["pred"] else None),
      "note": "hardware-independent counts; one model, one seed, these prompts only"}


def confidence(rk, shares):
    """the index's own confidence (count share of its first candidate) against being right, and what choosing the
    4-thread scheme per cycle from it would give."""
    r = np.concatenate(rk); sh = np.concatenate(shares)
    out = {"buckets_of_top_share": []}
    for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, .95), (.95, 1.01)):
        sel = (sh >= lo) & (sh < hi)
        out["buckets_of_top_share"].append({"share_from": lo, "share_to": min(hi, 1.0), "fraction_of_positions": float(sel.mean()),
                                            "p_first_guess_right": float((r[sel] == 0).mean()) if sel.any() else None,
                                            "p_second_guess_right": float((r[sel] == 1).mean()) if sel.any() else None,
                                            "p_third_guess_right": float((r[sel] == 2).mean()) if sel.any() else None})
    ntok = sum(len(x) for x in rk)
    out["positions_per_cycle_chain4_if_share_at_least_theta_else_mixed4"] = {
        str(th): float(ntok / sum(ss.cycles_chain_or_mixed(a, b, th) for a, b in zip(rk, shares))) for th in (0.0, 0.3, 0.4, 0.5, 0.6, 1.01)}
    out["note"] = "theta 0.0 = always chain4, 1.01 = always mixed4; counts only, such a decoder was not built"
    return out


def summarise(ranks, inlists, tails, P):
    """ranks: {pred: [rank array per sequence]}; inlists, tails: [array per sequence]."""
    out = {}
    il = np.concatenate(inlists); tl = np.concatenate(tails)
    n = len(il)
    out["positions"] = int(n)
    out["choice_in_short_list_at_index_position_1_2_3_4"] = [float((il == i).mean()) for i in range(4)]
    out["choice_in_short_list_first_8_16_64"] = [float(((il >= 0) & (il < k)).mean()) for k in (8, 16, 64)]
    out["choice_is_tail_token"] = float((il < 0).mean())
    out["tail_evaluations_per_position"] = float(tl.mean())
    out["predictors"] = {}
    for pn, rk in ranks.items():
        r = np.concatenate(rk)
        q = [float((r == i).mean()) for i in range(R)]
        # runs of consecutive rank-0 hits inside each sequence (what a chain can use)
        runs = []
        for s in rk:
            c = 0
            for v in s:
                if v == 0:
                    c += 1
                else:
                    runs.append(c); c = 0
            runs.append(c)
        runs = np.asarray(runs)
        hit = np.concatenate([s[1:] == 0 for s in rk]); prev = np.concatenate([s[:-1] == 0 for s in rk])
        d = {"q_rank_1_2_3_4": q, "q_any_of_first_2_3_4": [float(sum(q[:k])) for k in (2, 3, 4)],
             "p_hit_given_previous_hit": float(hit[prev].mean()) if prev.any() else None,
             "p_hit_given_previous_miss": float(hit[~prev].mean()) if (~prev).any() else None,
             "mean_run_of_first_guess_hits": float(runs.mean()), "schemes": {}}
        for sc in SCHEMES:
            sname, spec = (sc, sc) if isinstance(sc, str) else sc
            cyc = pos = cyc_gen = 0
            acc = None
            for s, tl_s in zip(rk, tails):
                res = ss.simulate(s, tl_s, P, spec)
                cyc += res["cycles"]; pos += res["positions"]
                acc = res["accepted_by_slot"] if acc is None else [x + y for x, y in zip(acc, res["accepted_by_slot"])]
                # generation only: the same sequence as if the prompt were one token (every position needs a choice)
                cyc_gen += ss.simulate(s, tl_s, 1, spec)["cycles"]
            nthr = len(acc) + 1
            d["schemes"][sname] = {
                "threads": nthr,
                "positions_per_cycle_generated_tokens": float(sum(len(s) for s in rk) / cyc_gen),
                "positions_per_cycle_incl_pipelined_prompt": float(pos / cyc),
                "independent_formula": float(ss.expected_tokens(q, spec)),
                "accepted_by_slot_incl_prompt": acc,
                "cpu_per_token_relative_to_one_thread_if_cycle_costs_one_step": float(nthr * cyc_gen / sum(len(s) for s in rk))}
        out["predictors"][pn] = d
    return out


# ---- warm material for the learned table: the model's own greedy continuations of TRAINING prompts -----------------
n_idx = int(meta["index_tokens"])
_train = np.load(os.path.join(ROOT, "data", "tok", "ts_bpe8k_train.npy"), mmap_mode="r")
warm_prompts, n_excl = ss.training_prompts(_train, n_idx, SEP, int(A["warm_prompts"]), ALL_PROMPTS, PROMPT)
warm_seqs = [tf.generate_escape_fast(p, NEW, m, 0, *FW, heads, *HD, *E, *SC)[0] for p in warm_prompts]
GB = 18
LEARNED = {"last3_cold": (1, 1, 0), "last53_cold": (2, 1, 0), "last853_cold": (3, 1, 0),      # name: (orders, learn, warm prompts)
           "last853_warm500": (3, 1, 500), "last853_warm": (3, 1, len(warm_seqs)), "last853_warm_frozen": (3, 0, len(warm_seqs)),
           "last3_warm": (1, 1, len(warm_seqs))}
R_["learned_table"] = {"bits": GB, "warm_training_prompts": len(warm_seqs),
                       "training_prompts_skipped_because_equal_to_an_evaluation_prompt": n_excl,
                       "note": "the decoder's guess table code replayed over the prompts of a set in order (the table carries over "
                               "from one prompt to the next, as in a session); cold = empty at the first prompt; warm = filled "
                               "with the model's greedy continuations of distinct TRAINING prompts first (none equal to an "
                               "evaluation prompt); frozen = no learning while decoding"}


def measure(starts):
    """all statistics for one prompt set."""
    out = {"sequences": len(starts)}
    # ---- free-running greedy text (what decoding sees) ----
    ranks = {k: [] for k in PRED}
    inlists, tails, seqs = [], [], []
    for s in starts:
        o, nt, _ = tf.generate_escape_fast(ev[s:s + PROMPT], NEW, m, 0, *FW, heads, *HD, *E, *SC)
        choice, tail, inlist, head = ss.trace_sequence(o, PROMPT, m, 0, *FW, heads, *HD, *E, *SC)
        assert (choice == o[PROMPT:]).all() and tail.sum() == nt, "the trace must reproduce the engine"
        inlists.append(inlist); tails.append(tail); seqs.append(o)
        for k, (pc, PR, pm) in PRED.items():
            ranks[k].append(ss.trace_ranks(o, o[PROMPT:], PROMPT, m, E, pc, PR, R, pm))
    known = {}
    for name, (nord, learn, nwarm) in LEARNED.items():           # the "last choice" predictor
        gt = np.zeros((len(sd.GORD), 1 << GB), dtype=np.uint64)
        for q in warm_seqs[:nwarm]:
            sd._gt_learn_sequence(gt, GB, nord, q, PROMPT, W[0].shape[0])
        ranks[name] = []
        kn_all = 0
        for o in seqs:
            rk, kn = ss.trace_ranks_learned(gt, GB, nord, learn, o, o[PROMPT:], PROMPT, m, E, 3)
            ranks[name].append(rk); kn_all += kn
        known[name] = kn_all / (len(seqs) * NEW)
    out["greedy_continuations"] = summarise(ranks, inlists, tails, PROMPT)
    out["greedy_continuations"]["index_confidence"] = confidence(ranks["index"], [ss.trace_top_share(o, PROMPT, NEW, m, E) for o in seqs])
    out["greedy_continuations"]["learned_table_knew_the_context"] = known
    # how repetitive are the continuations themselves: tokens of a continuation covered by a 5-gram that already
    # occurred in an EARLIER continuation of the set
    seen, rep, tot = set(), 0, 0
    for o in seqs:
        g5 = [tuple(int(v) for v in o[t - 4:t + 1]) for t in range(PROMPT + 4, len(o))]
        rep += sum(1 for x in g5 if x in seen); tot += len(g5)
        seen.update(g5)
    out["greedy_continuations"]["fraction_of_5grams_seen_in_an_earlier_continuation"] = rep / max(1, tot)
    # ---- real text, teacher-forced: the model's choice after the true prefix ----
    ranks_tf = {k: [] for k in PRED}
    inl_tf, tails_tf = [], []
    n_pos = n_model_right = n_index_right = n_head_right = 0
    for s in starts:
        seq = ev[s:s + PROMPT + NEW]
        if len(seq) < PROMPT + NEW:
            continue
        choice, tail, inlist, head = ss.trace_sequence(seq, PROMPT, m, 0, *FW, heads, *HD, *E, *SC)
        inl_tf.append(inlist); tails_tf.append(tail)
        truth = seq[PROMPT:]
        n_pos += len(truth); n_model_right += int((choice == truth).sum()); n_head_right += int((head == truth).sum())
        for k, (pc, PR, pm) in PRED.items():
            ranks_tf[k].append(ss.trace_ranks(seq, choice, PROMPT, m, E, pc, PR, R, pm))
        n_index_right += int((ss.trace_ranks(seq, truth, PROMPT, m, E, 0, own, 1) == 0).sum())
    out["real_text_teacher_forced"] = summarise(ranks_tf, inl_tf, tails_tf, PROMPT)
    out["real_text_teacher_forced"].update(model_exact_choice_equals_true_token=n_model_right / n_pos,
                                           model_head_only_choice_equals_true_token=n_head_right / n_pos,
                                           index_first_candidate_equals_true_token=n_index_right / n_pos)
    return out


R_["by_set"] = {}
for sname in ("clean", "strict", "memorised"):
    R_["by_set"][sname] = measure(SETS[sname][:int(A["nseq"])])
    g = R_["by_set"][sname]["greedy_continuations"]["predictors"]
    print(sname, "greedy, first guess right:", json.dumps({k: round(v["q_rank_1_2_3_4"][0], 4) for k, v in g.items()}), flush=True)
    print(sname, "chain4 positions/cycle:", json.dumps({k: round(v["schemes"]["chain4"]["positions_per_cycle_generated_tokens"], 3) for k, v in g.items()}), flush=True)
# the headline set at the top level (what experiments/q5c_tables.py and the notes quote)
R_["headline_set"] = "clean"
R_["sequences"] = R_["by_set"]["clean"]["sequences"]
R_["greedy_continuations"] = R_["by_set"]["clean"]["greedy_continuations"]
R_["real_text_teacher_forced"] = R_["by_set"]["clean"]["real_text_teacher_forced"]
R_["seconds"] = time.time() - t0
R_["machine"] = A["machine"]
json.dump(R_, open(os.path.join(ROOT, "results", f"q5_hit_rates_{NAME}{A['tag']}.json"), "w"), indent=1)
