"""q9n: bits/byte of existing checkpoints on the CLEAN evaluation stories (worker q9; the "alternative for work already
done on the raw files" of the data-contamination notice in experiments/tasks/COMMON.md on main-io9rgj).

The evaluation set of worker w7 = the first 1,891 stories of the raw validation file; 602 of them are verbatim in the
raw train file. This script scores every story separately, with the unchanged conventions, and reports bits/byte for
    all (contaminated), clean (dup = 0), strict (dup = 0 and near = 0), in_train (dup = 1),
    in_train_copy_in_index / in_train_no_copy_in_index (is a verbatim copy inside train tokens [0, n_index)?)
A group's number = bits of its stories' tokens 2.. / UTF-8 bytes of its stories' text (flags: results/q9_prompt_flags.json).

  python experiments/q9n_clean_eval.py tiny NAME [threads=2]      our models (checkpoints of 06d): data/ckpt/ts_<NAME>.pt
        same evaluation as 06d (stream SEP story SEP ..., windows of T, stride T/2, second half scored); the sum over
        all stories must reproduce bits_per_byte_excl_first_token of results/exp06_ts_<NAME>.json
  python experiments/q9n_clean_eval.py dense MODEL [layouts=orig,double]     published TinyStories-<MODEL>
        w7's convention (06b: each story on its own, no leading token, tokens 2.. charged), bytes always those of the
        original (.txt) layout; layouts as in q9h_dense_layout_check.py (orig = the .txt file; double = blank line
        between paragraphs; optionally parquet = the dataset's parquet form); totals must reproduce
        results/q9_layout_check_<MODEL>.json. Layouts already in the output file are not recomputed.
Out: results/q9_clean_eval_<NAME or tsMODEL>.json   (group numbers and the per-story bits)
"""
import json, math, os, re, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
MACHINE = "cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware"


def group_masks(fl):
    dup, near, inx = (np.array(fl[k], bool) for k in ("dup", "near", "copy_whole_in_index"))
    return {"all": np.ones(len(dup), bool), "clean": ~dup, "strict": ~dup & ~near, "in_train": dup,
            "in_train_copy_in_index": dup & inx, "in_train_no_copy_in_index": dup & ~inx}


def by_group(bits, nbytes, masks):
    bits, nbytes = np.asarray(bits, float), np.asarray(nbytes, float)
    return {g: {"stories": int(m.sum()), "utf8_bytes": int(nbytes[m].sum()), "bits_per_byte": float(bits[m].sum() / nbytes[m].sum())}
            for g, m in masks.items()}


if __name__ == "__main__":
    kind, NAME = sys.argv[1], sys.argv[2]
    A = dict(threads=2, layouts="orig,double")
    for kv in sys.argv[3:]:
        k, v = kv.split("=", 1); A[k] = int(v) if isinstance(A[k], int) else v
    torch.set_num_threads(int(A["threads"]) if kind == "tiny" else 1)
    stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
    nbytes = np.array([len(s.encode("utf-8")) for s in stories])
    fl = json.load(open(os.path.join(ROOT, "results", "q9_prompt_flags.json")))["evaluation_set_flags"]
    assert fl["bytes"] == nbytes.tolist(), "flags and evaluation stories are not the same stories"
    masks = group_masks(fl)
    t0 = time.time()
    R = {"machine": MACHINE, "evaluation_set": "first 1,891 stories of the raw TinyStories-valid.txt (worker w7's set)",
         "flags": "results/q9_prompt_flags.json (equal to results/tinystories_eval_v1_flags.json of main-io9rgj)",
         "convention": "bits of story tokens 2.. / UTF-8 bytes of the story text, restricted to the stories of the group"}

    if kind == "tiny":
        import tinystories_common as tc
        from escape_lm import Head
        from tiny_lm import LM
        ref = json.load(open(os.path.join(ROOT, "results", f"exp06_ts_{NAME}.json")))
        a = ref["args"]
        d, L, T, M_, FULL = int(a["d"]), int(a["L"]), int(a["T"]), int(a["m"]), bool(int(a["full"]))
        inf = tc.info()
        V, SEP = inf["vocab"], inf["sep_id"]
        ev = torch.from_numpy(tc.load_eval().astype(np.int64))
        if FULL:
            model = LM(V, d, L, T)
        else:
            model = Head(V, d, L, T, M_, tc.cached_index(int(a["n_index"]), V), 0, bool(int(a["prior"])))
        model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{NAME}.pt"), map_location="cpu"))
        model.eval()
        n, half = len(ev) - 1, T // 2
        starts = list(range(0, n - T + 1, half))
        covered = starts[-1] + T
        lo_of = {s: (0 if s == 0 else half) for s in starts}
        if covered < n:
            starts.append(n - T); lo_of[n - T] = covered - (n - T)
        lp = np.zeros(n)
        with torch.no_grad():
            for b in range(0, len(starts), 128):
                st = starts[b:b + 128]
                x = torch.stack([ev[s:s + T] for s in st]); y = torch.stack([ev[s + 1:s + T + 1] for s in st])
                r = (torch.log_softmax(model(x), -1).gather(2, y[..., None])[..., 0] if FULL else model.logp(x, y)[0]).double()
                for i, s in enumerate(st):
                    lp[s + lo_of[s]:s + T] = r[i, lo_of[s]:].numpy()
        tg, prev = ev[1:].numpy(), ev[:-1].numpy()
        story = np.cumsum(prev == SEP) - 1                       # story index of every target position
        charged = (tg != SEP) & (prev != SEP)                    # story tokens 2..
        assert story.max() == len(stories) - 1 and (tg == SEP).sum() == len(stories)
        bits = np.bincount(story[charged], weights=-lp[charged] / math.log(2), minlength=len(stories))
        tot = float(bits.sum() / nbytes.sum())
        R.update(model=NAME, checkpoint=f"data/ckpt/ts_{NAME}.pt", args=a,
                 reference_all_stories_bits_per_byte=ref["eval"]["bits_per_byte_excl_first_token"],
                 reproduced_all_stories_bits_per_byte=tot, groups=by_group(bits, nbytes, masks),
                 per_story_bits_tokens_2_on=[round(float(b), 4) for b in bits])
        assert abs(tot - ref["eval"]["bits_per_byte_excl_first_token"]) < 2e-6, (tot, ref["eval"]["bits_per_byte_excl_first_token"])
        out = os.path.join(ROOT, "results", f"q9_clean_eval_{NAME}.json")
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from q9h_dense_layout_check import score_texts
        cache = os.path.join(ROOT, "models", "hf")
        tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=cache)
        model = AutoModelForCausalLM.from_pretrained(f"roneneldan/TinyStories-{NAME}", cache_dir=cache).eval()
        def parquet_texts():                                # the stories as they are in the dataset's parquet file (as q9h)
            import pyarrow.parquet as pq
            from huggingface_hub import hf_hub_download
            fp = hf_hub_download("roneneldan/TinyStories", "data/validation-00000-of-00001-869c898b519ad725.parquet",
                                 repo_type="dataset", local_dir=os.path.join(ROOT, "data", "tinystories_parquet"))
            pv = [t.strip() for t in pq.read_table(fp).column("text").to_pylist()][:len(stories)]
            flat = lambda t: re.sub(r"\s+", " ", t)
            assert all(flat(x) == flat(y) for x, y in zip(pv, stories) if y.isascii()), "parquet and .txt stories are not aligned"
            return pv
        texts = {"orig": lambda: stories, "double": lambda: [re.sub(r"\n+", "\n\n", s) for s in stories], "parquet": parquet_texts}
        chk = json.load(open(os.path.join(ROOT, "results", f"q9_layout_check_{NAME}.json")))["layouts"]
        R.update(model=f"roneneldan/TinyStories-{NAME}", layouts={})
        out = os.path.join(ROOT, "results", f"q9_clean_eval_ts{NAME}.json")
        if os.path.exists(out):                             # layouts already computed are kept (restart after an interruption)
            R["layouts"] = json.load(open(out))["layouts"]
        for name in A["layouts"].split(","):
            if name in R["layouts"]:
                print(NAME, name, "already in", out, flush=True)
                continue
            t1 = time.time()
            ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts[name]()]
            bits = np.array([float(b.sum()) for b in score_texts(model, ids)])
            tot = float(bits.sum() / nbytes.sum())
            R["layouts"][name] = {"reproduced_all_stories_bits_per_byte": tot,
                                  "q9h_all_stories_bits_per_byte": chk[name]["bits_per_byte"],
                                  "groups": by_group(bits, nbytes, masks), "seconds": round(time.time() - t1, 1),
                                  "per_story_bits_tokens_2_on": [round(float(b), 4) for b in bits]}
            print(NAME, name, {g: round(v["bits_per_byte"], 4) for g, v in R["layouts"][name]["groups"].items()}, flush=True)
            assert abs(tot - chk[name]["bits_per_byte"]) < 2e-6, (name, tot, chk[name]["bits_per_byte"])
            json.dump(R, open(out, "w"), indent=1)
    R["seconds"] = round(time.time() - t0, 1) if kind == "tiny" else round(sum(v["seconds"] for v in R["layouts"].values()), 1)
    json.dump(R, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in R.items() if k not in ("per_story_bits_tokens_2_on", "layouts", "args")}, indent=1))
