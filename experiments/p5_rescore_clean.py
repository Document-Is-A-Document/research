"""Task p5: re-score saved models on the CLEAN evaluation stories (DATA CONTAMINATION NOTICE in
experiments/tasks/COMMON.md: 602 of the 1,891 evaluation stories occur verbatim in the raw train file, hence in the
n-gram index; scores on them are memorisation).

  python experiments/p5_rescore_clean.py NAME[@ckpt_suffix] [NAME ...] [threads=1] [dev=1]
In : results/p5_ts_<NAME>.json (arguments), data/ckpt/p5_<NAME><suffix>.pt, results/tinystories_eval_v1_flags.json
     (dup / near per evaluation story, experiments/06a1_eval_v1_flags.py), data/tinystories/eval_stories.json
Out: results/p5_clean_<NAME><suffix>.json
One evaluation pass exactly as in the training script (windows of T, stride T/2, second half scored; the context of a
story's tokens may contain the stories before it in the stream, whatever their flags). The per-token results are
then summed per story, and reported for three groups of stories, each with the convention of the reference table
restricted to that group (bits of story tokens 2.. / UTF-8 bytes of the stories of the group):
   all     the 1,891 stories (CONTAMINATED; must reproduce the number stored by the training script)
   clean   dup = 0              1,289 stories, 1,042,199 bytes   <- headline
   strict  dup = 0 and near = 0 1,133 stories,   915,266 bytes
   dup     dup = 1                602 stories (memorised by the index; for the record)
dev=1: also the dev slice (last 400,000 tokens of the raw train stream), all tokens and only the stories that occur
NOWHERE earlier in the train stream (the raw stream repeats stories; none of the dev stories has a copy in the index
slice train[:200M], 171 of 1,626 have one in the gradient region; flags computed here from the token streams and
cached in data/p5_dev_clean_mask.npy, counts in results/p5_dev_flags.json).
"""
import hashlib, json, math, os, sys
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
from trunk_lm import TrunkHead  # noqa: E402

specs = [a for a in sys.argv[1:] if "=" not in a]
opts = dict(threads="1", dev="1")
opts.update(dict(a.split("=") for a in sys.argv[1:] if "=" in a))
torch.set_num_threads(int(opts["threads"]))
inf = tc.info()
V, SEP = inf["vocab"], inf["sep_id"]
N_INDEX = 200_000_000
IDX = tc.cached_index(N_INDEX, V)
flags = json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))
texts = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
nbytes = np.array([len(s.encode("utf-8")) for s in texts])
dup, near = np.array(flags["dup"], dtype=bool), np.array(flags["near"], dtype=bool)
assert len(texts) == len(dup) == 1891 and int(nbytes.sum()) == inf["eval"]["utf8_bytes_story_text"]
GROUPS = {"all": np.ones(len(dup), dtype=bool), "clean": ~dup, "strict": ~dup & ~near, "dup": dup}
assert int(GROUPS["clean"].sum()) == 1289 and int(nbytes[GROUPS["clean"]].sum()) == 1042199
assert int(GROUPS["strict"].sum()) == 1133 and int(nbytes[GROUPS["strict"]].sum()) == 915266
ev = tc.load_eval().astype(np.int64)
is_sep_stream = ev == SEP
assert int(is_sep_stream.sum()) == len(texts) + 1 and is_sep_stream[0]
story_of_target = np.cumsum(is_sep_stream)[:-1] - 1            # for the target at stream position i+1: its story
tg, prev = ev[1:], ev[:-1]
t_sep = tg == SEP
t_first = (prev == SEP) & ~t_sep
t_rest = ~t_sep & ~t_first


def dev_clean_mask():
    """targets of the dev slice that belong to a complete story which does not occur as a story in the index slice."""
    p = os.path.join(ROOT, "data", "p5_dev_clean_mask.npy")
    stream = np.load(os.path.join(tc.TOK, "ts_bpe8k_train.npy"), mmap_mode="r")
    n_dev = 400000
    dev = np.ascontiguousarray(stream[len(stream) - n_dev:])
    if os.path.exists(p):
        return dev.astype(np.int64), np.load(p)
    h = lambda a: hashlib.blake2b(a.tobytes(), digest_size=10).digest()

    def story_set(lo, hi):
        part = np.ascontiguousarray(stream[lo:hi])
        cuts = np.flatnonzero(part == SEP)
        return {h(part[a + 1:b]) for a, b in zip(cuts[:-1], cuts[1:])}, len(cuts) - 1

    index_stories, n_index_stories = story_set(0, N_INDEX)
    later_stories = set()                                      # stories of the rest of the stream before the dev slice
    for lo in range(N_INDEX, len(stream) - n_dev, 50_000_000):
        later_stories |= story_set(lo, min(len(stream) - n_dev, lo + 50_000_000))[0]
    cuts = np.flatnonzero(dev == SEP)
    mask = np.zeros(n_dev - 1, dtype=bool)                     # per target (dev[1:])
    n_dev_stories = n_in_index = n_in_later = 0
    for a, b in zip(cuts[:-1], cuts[1:]):                      # story = dev[a+1:b], its end marker = dev[b]
        n_dev_stories += 1
        k = h(dev[a + 1:b])
        n_in_index += k in index_stories
        n_in_later += k in later_stories
        if k not in index_stories and k not in later_stories:
            mask[a:b] = True                                   # targets at stream positions a+1..b
    # the same statistic for the gradient slices used in training (how often a gradient story has a copy in the index)
    grad = {}
    for name, lo, hi in (("train[200M:260M] (40M-token runs)", N_INDEX, N_INDEX + 60_000_000),
                         ("train[200M:457.9M] (240M-token runs)", N_INDEX, N_INDEX + 257_900_000)):
        part = np.ascontiguousarray(stream[lo:hi])
        c = np.flatnonzero(part == SEP)
        n = hit = 0
        for a, b in zip(c[:-1], c[1:]):
            n += 1
            hit += h(part[a + 1:b]) in index_stories
        grad[name] = {"stories": n, "also_in_index_slice": int(hit), "fraction": hit / n}
    json.dump({"dev_tokens": n_dev, "dev_complete_stories": n_dev_stories, "dev_stories_also_in_index_slice": n_in_index,
               "dev_stories_also_in_train_200M_to_dev_start": n_in_later,
               "dev_targets_in_clean_stories": int(mask.sum()), "index_slice_stories": n_index_stories,
               "gradient_slices": grad,
               "definition": "a story (token sequence between two separators) of the dev or gradient slice counts as "
                             "'in the index slice' if the identical token sequence is a story of train[:200M]"},
              open(os.path.join(ROOT, "results", "p5_dev_flags.json"), "w"), indent=1)
    np.save(p, mask)
    return dev.astype(np.int64), mask


def score(model, T, arr):
    """per-target arrays: natural-log prob, exact-greedy correct, head-only-greedy correct, in shortlist, needs tail."""
    a = torch.from_numpy(arr)
    n = len(a) - 1
    half = T // 2
    starts = list(range(0, n - T + 1, half))
    covered = starts[-1] + T
    lo_of = {s: (0 if s == 0 else half) for s in starts}
    if covered < n:
        starts.append(n - T); lo_of[n - T] = covered - (n - T)
    outs = [np.zeros(n) for _ in range(5)]
    with torch.no_grad():
        for b in range(0, len(starts), 32):
            st = starts[b:b + 32]
            x = torch.stack([a[s:s + T] for s in st]); y = torch.stack([a[s + 1:s + T + 1] for s in st])
            lp, in_sl, pesc, ht, et, need = model.logp(x, y)
            res = (lp.double(), (et == y).double(), (ht == y).double(), in_sl.double(), need.double())
            for i, s in enumerate(st):
                lo = lo_of[s]
                for o, r in zip(outs, res):
                    o[s + lo:s + T] = r[i, lo:].numpy()
    return outs


for spec in specs:
    name, _, suffix = spec.partition("@")
    meta = json.load(open(os.path.join(ROOT, "results", f"p5_ts_{name}.json")))
    A = meta["args"]
    assert int(A["n_index"]) == N_INDEX
    ck = torch.load(os.path.join(ROOT, "data", "ckpt", f"p5_{name}{suffix}.pt"), map_location="cpu")
    T = int(A["T"])
    model = TrunkHead(V, int(A["d"]), int(A["L"]), T, int(A["m"]), IDX, int(A["K"]), int(A["D"]), int(A["Lt"]), bool(int(A["prior"])),
                      float(A.get("inj_scale", 1.0)), bool(int(A.get("gate", 0))), bool(int(A.get("detach_in", 0)))).eval()
    model.load_compat(ck["model"])
    lp, ex, ho, insl, need = score(model, T, ev)
    bits = -lp / math.log(2)
    R = {"name": name, "checkpoint": f"p5_{name}{suffix}.pt", "checkpoint_step": ck.get("step"), "args": A, "groups": {}}
    for g, sm in GROUPS.items():
        m = sm[story_of_target]
        nb = int(nbytes[sm].sum())
        E = {"stories": int(sm.sum()), "utf8_bytes": nb, "tokens_2_onward": int((m & t_rest).sum()),
             "bits_per_byte": float(bits[m & t_rest].sum() / nb),
             "bits_per_token_2_onward": float(bits[m & t_rest].mean()),
             "bits_per_byte_everything_charged": float(bits[m].sum() / nb),
             "top1_exact_greedy_tokens_2_onward": float(ex[m & t_rest].mean()),
             "top1_exact_greedy_content_tokens": float(ex[m & ~t_sep].mean()),
             "top1_head_only_greedy_tokens_2_onward": float(ho[m & t_rest].mean()),
             "true_token_in_shortlist": float(insl[m].mean()), "frac_positions_greedy_needs_tail": float(need[m].mean()),
             "bytes_per_content_token": nb / int((m & ~t_sep).sum())}
        md = model.madds(E["frac_positions_greedy_needs_tail"])
        E["madds_per_token_exact_greedy"] = md["total_per_token"]
        E["madds_per_byte_exact_greedy"] = md["total_per_token"] / E["bytes_per_content_token"]
        R["groups"][g] = E
    stored = meta.get("eval", {}).get("bits_per_byte_excl_first_token")
    if not suffix and stored is not None:
        R["all_stories_number_stored_by_training_script"] = stored
        assert abs(stored - R["groups"]["all"]["bits_per_byte"]) < 2e-5, (stored, R["groups"]["all"]["bits_per_byte"])
    if int(opts["dev"]):
        dev, dmask = dev_clean_mask()
        dlp = score(model, T, dev)[0]
        dbits = -dlp / math.log(2)
        R["dev"] = {"bits_per_token_all": float(dbits.mean()), "bits_per_token_stories_nowhere_earlier_in_train": float(dbits[dmask].mean()),
                    "targets_all": int(len(dbits)), "targets_in_stories_nowhere_earlier_in_train": int(dmask.sum())}
    json.dump(R, open(os.path.join(ROOT, "results", f"p5_clean_{name}{suffix}.json"), "w"), indent=1)
    print(spec, "bits/byte all (contaminated) %.4f | clean %.4f | strict %.4f | dup %.4f" % tuple(R["groups"][g]["bits_per_byte"] for g in ("all", "clean", "strict", "dup")),
          "| top-1 clean %.3f" % R["groups"]["clean"]["top1_exact_greedy_tokens_2_onward"],
          ("| dev all %.4f clean %.4f" % (R["dev"]["bits_per_token_all"], R["dev"]["bits_per_token_stories_nowhere_earlier_in_train"])) if "dev" in R else "", flush=True)
