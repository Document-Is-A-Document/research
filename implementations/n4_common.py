"""Shared helpers for task n4 (teacher-compiled soft index) in the GPT-2 compact token stream of experiments/06h.

Token stream (06h):  train = story SEP story SEP ...,  eval = SEP story SEP ... SEP   (compact ids, SEP = 0, UNK = 1)
Split of the train stream used by every n4 run (no overlap, M17):
    index region     train[0 : n_index]                 n_index <= GRAD_START   (hard counts or teacher soft counts)
    gradient region  train[GRAD_START : GRAD_START + n_grad]
Evaluation: the fixed evaluation stories of 06a (first stories of the CLEAN validation file), reported on all of them
and on the strict subset without near-duplicates (data/tinystories/valid_clean_neardup_flags.json, flag 0).
"""
import json, os, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOK = os.path.join(ROOT, "data", "tok")
D4 = os.path.join(ROOT, "data", "n4")
GRAD_START = 340_000_158          # the first story start at or after 340M (train[GRAD_START - 1] is a separator)
EOT, NL = 50256, 198


def info():
    return json.load(open(os.path.join(ROOT, "results", "n4_gpt2tok_clean.json")))


def train_stream():
    return np.load(os.path.join(TOK, "ts_gpt2c_train.npy"), mmap_mode="r")


def load_eval():
    return np.load(os.path.join(TOK, "ts_gpt2c_eval.npy"))


def cmap():
    return np.load(os.path.join(TOK, "ts_gpt2c_map.npy"))


def load_slice(start, n):
    tr = train_stream()
    assert 0 <= start and start + n <= len(tr), f"train stream has only {len(tr)} tokens"
    return np.ascontiguousarray(tr[start:start + n])


def eval_story_info():
    """For the evaluation stream: story index of every position (SEP positions belong to the story they end; the
    leading SEP gets -1), UTF-8 bytes per story, and the near-duplicate flag per story (1 = shares its first 120
    normalised characters with a train story)."""
    ev = load_eval()
    st = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
    nbytes = np.array([len(s.encode("utf-8")) for s in st], dtype=np.int64)
    flags = np.array(json.load(open(os.path.join(ROOT, "data", "tinystories", "valid_clean_neardup_flags.json")))[:len(st)], dtype=np.int64)
    sid = np.cumsum(ev == 0) - 1                      # leading SEP -> 0, tokens of story k -> k, its closing SEP -> k+1
    sid = np.where(ev == 0, sid - 1, sid)             # closing SEP of story k -> k; leading SEP -> -1
    assert sid.max() == len(st) - 1 and len(flags) == len(st)
    return sid, nbytes, flags


def bits_report(lp_nat, ev, sid, nbytes, flags):
    """lp_nat[i] = natural-log probability of ev[i+1] (every evaluation token after the leading SEP).
    Returns bits/byte and bits/token under the three conventions of tinystories_common.split_bits, on all
    evaluation stories and on the strict subset (near-duplicate flag 0)."""
    from tinystories_common import split_bits
    tg, prev, s = ev[1:], ev[:-1], sid[1:]
    out = {}
    for name, keep_story in (("all", np.ones(len(nbytes), dtype=bool)), ("strict", flags == 0)):
        k = keep_story[s]
        R = split_bits(np.asarray(lp_nat)[k], tg[k], 0, int(nbytes[keep_story].sum()), prev[k])
        R["stories"] = int(keep_story.sum())
        out[name] = R
    return out


def index_path(name):
    return os.path.join(ROOT, "data", "idx", f"n4_{name}.npz")


def save_index(name, IDX):
    os.makedirs(os.path.join(ROOT, "data", "idx"), exist_ok=True)
    np.savez(index_path(name), **{f"a{i}": a for i, a in enumerate(IDX)})


def load_index(name):
    z = np.load(index_path(name))
    return [z[f"a{i}"] for i in range(len(z.files))]


def hard_index(n_index, V, threads=1):
    """The project's standard successor index (escape_lm.build_index: raw counts at the 3-token-context level,
    continuation counts below) over train[:n_index] of the compact stream, built with worker p3's memory-lean
    builder (implementations/lean_index.py, identical arrays), cached as data/idx/n4_hard_<n>.npz."""
    name = f"hard_{n_index}"
    if os.path.exists(index_path(name)):
        return load_index(name)
    from lean_index import build_index_lean
    t0 = time.time()
    IDX = build_index_lean(load_slice(0, n_index), V, 4, 1 << 23, threads)
    save_index(name, IDX)
    print("hard index built", n_index, "tokens", round(time.time() - t0), "s", round(sum(a.nbytes for a in IDX) / 1e9, 3), "GB", flush=True)
    return IDX


def teacher_paths(model, start, n):
    b = os.path.join(D4, f"teach_{model}_{start}_{n}")
    return b + "_ids.u16", b + "_p.f16", b + "_ptrue.f32", b + "_meta.json"


def open_teacher(model, start, n, K=32, mode="r"):
    """memmaps (ids [n,K] uint16, p [n,K] float16, p_true [n] float32): row i = the teacher's distribution of the
    token that follows stream position start+i, in student tokens (implementations/n4_teacher.py)."""
    pi, pp, pt, _ = teacher_paths(model, start, n)
    if mode == "w+":
        os.makedirs(D4, exist_ok=True)
    return (np.memmap(pi, dtype=np.uint16, mode=mode, shape=(n, K)), np.memmap(pp, dtype=np.float16, mode=mode, shape=(n, K)),
            np.memmap(pt, dtype=np.float32, mode=mode, shape=(n,)))


class TeacherStore:
    """Teacher rows by stream position, stitched from the COMPLETE segment files written by experiments/n4a."""
    def __init__(self, model, K=32):
        import glob
        self.K, self.segs = K, []
        for f in sorted(glob.glob(os.path.join(D4, f"teach_{model}_*_meta.json"))):
            start, n = (int(v) for v in os.path.basename(f)[:-len("_meta.json")].split("_")[2:4])
            if json.load(open(f)).get("done", 0) >= n:
                self.segs.append((start, n) + open_teacher(model, start, n, K))
        self.segs.sort(key=lambda s: s[0])

    def covered(self, s, e):
        pos = s
        for a, n, *_ in self.segs:
            if a <= pos < a + n:
                pos = a + n
        return pos >= e

    def _parts(self, s, e, which):
        out, pos = [], s
        for seg in self.segs:
            a, n = seg[0], seg[1]
            if a <= pos < a + n and pos < e:
                hi = min(e, a + n)
                out.append(seg[which][pos - a:hi - a]); pos = hi
        assert pos >= e, f"teacher rows {s}..{e} are not covered by complete segments"
        return out[0] if len(out) == 1 else np.concatenate(out)

    def fetch(self, s, e):
        return self._parts(s, e, 2), self._parts(s, e, 3)

    def p_true(self, s, e):
        return self._parts(s, e, 4)


def heldout_diagnostics(IDX, held, V, m=64):
    """Network-free quality of an index on a held-out token stream `held` (len 2n+1; never the evaluation set).
    Coverage of the true next token by the m- and 16-candidate lists, and the "count head": the two-level
    distribution of escape_lm.Head with the network removed,
        P(w)   = softmax over list + ESC of [ a * log share(w) + b_level(w) ],  ESC logit = e          (6 scalars)
        P(w)   = P(ESC) * unigram(w) / (unigram mass outside the list)          for w outside the list
    fitted by maximum likelihood on the first half of `held` and scored on the second half (bits/token)."""
    import torch
    from escape_lm import batch_shortlists
    n = (len(held) - 1) // 2
    x = held[:-1].reshape(1, -1).astype(np.int64)
    y = held[1:]
    out = {"heldout_tokens_fit": n, "heldout_tokens_scored": n}
    c16 = batch_shortlists(x, 16, V, *IDX)[0][0]
    out["true_token_in_list_m16"] = float((c16 == y[:, None]).any(1)[n:].mean())
    cand, feat, lev = (a[0] for a in batch_shortlists(x, m, V, *IDX))
    hit = cand == y[:, None]
    inl = hit.any(1)
    out[f"true_token_in_list_m{m}"] = float(inl[n:].mean())
    out["true_token_is_first_candidate"] = float(hit[n:, 0].mean())
    out["true_token_found_at_context_length_3_2_1_0"] = [float((lev[n:][hit[n:]] == c).sum() / n) for c in (3, 2, 1, 0)]
    out["mean_rank_of_true_token_when_in_list"] = float(hit[n:].argmax(1)[inl[n:]].mean())
    uni = np.full(V, 1e-12)
    uni[IDX[9]] = np.exp(IDX[10].astype(np.float64))
    uni /= uni.sum()
    lt = np.log(uni[y]) - np.log(np.maximum(1.0 - uni[cand].sum(1), 1e-9))        # log tail probability of the true token
    F, Lv, H = torch.from_numpy(feat), torch.from_numpy(lev), torch.from_numpy(hit)
    I, LT = torch.from_numpy(inl), torch.from_numpy(lt).float()
    par = torch.zeros(6, dtype=torch.float32, requires_grad=True)                # a - 1, b0..b3, e

    def nll(sl):
        z = (1.0 + par[0]) * F[sl] + par[1:5][Lv[sl]]
        head = torch.log_softmax(torch.cat([z, par[5].expand(z.shape[0], 1)], 1), 1)
        lp = torch.where(I[sl], (head[:, :m] * H[sl]).sum(1), head[:, m] + LT[sl])
        return -lp.mean()
    opt = torch.optim.LBFGS([par], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        v = nll(slice(0, n)); v.backward()
        return v
    opt.step(closure)
    with torch.no_grad():
        out["count_head_bits_per_token_fit_half"] = float(nll(slice(0, n)) / np.log(2))
        out["count_head_bits_per_token"] = float(nll(slice(n, 2 * n)) / np.log(2))
        z = (1.0 + par[0]) * F[n:] + par[1:5][Lv[n:]]
        head = torch.log_softmax(torch.cat([z, par[5].expand(z.shape[0], 1)], 1), 1)
        out["count_head_top1"] = float((cand[n:][np.arange(n), head[:, :m].argmax(1).numpy()] == y[n:]).mean())
        out["count_head_mean_p_escape"] = float(head[:, m].exp().mean())
    out["count_head_scalars_a_b0_b1_b2_b3_e"] = [float(1.0 + par[0].detach())] + [float(v) for v in par[1:].detach()]
    return out
