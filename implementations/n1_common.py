"""Shared helpers for task n1 (lagged heavy lane): GPT-2-compact token streams, slices, cached index, lag
schedule, scoring conventions.

Token streams (experiments/06h_tinystories_gpt2tok.py, CLEAN TinyStories):
    train = story SEP story SEP ...        eval = SEP story SEP ... SEP        (compact ids, SEP = 0, UNK = 1)
Split of the train stream (M17, no overlap by position; the data are de-duplicated, so none by content either):
    index      = train[:n_index]
    gradient   = whole stories from the first story start >= n_index, at most n_grad tokens      [g0, g1)
    validation = the whole stories after that, at most n_val tokens (progress curves and any choice)  [g1, v1)

Lag schedule. The fast lane reads token x_t and predicts x_p, p = t + 1. Blocks of K tokens are counted from the
start of each story (the SEP that ends a story belongs to it): q = p - story_start(p), block j = q // K.
    family "S" (synchronous): heavy state at the last token of block j-1  -> staleness p - src in 1..K
    family "P" (pipelined):   heavy state at the last token of block j-2  -> staleness in K+1..2K
No state exists for the first block of a story (S) or the first two (P): src = -1, staleness code 0.
    family "F" (fixed, a measurement, not a decoding schedule): every token sees the heavy state of the token K
                              places before it -> staleness exactly K (F with K=1 is S with K=1, F with K=2 is P
                              with K=1). It isolates the effect of staleness from the mixture of stalenesses
                              that one block-wise model has to serve.
"""
import json, os, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOK = os.path.join(ROOT, "data", "tok")
N1 = os.path.join(ROOT, "data", "n1")
SEP, UNK = 0, 1
TOK_INFO = os.path.join(ROOT, "results", "n1_gpt2tok_clean.json")       # this worker's run of 06h on the clean data


def tok_info():
    return json.load(open(TOK_INFO))


def load_train():
    return np.load(os.path.join(TOK, "ts_gpt2c_train.npy"), mmap_mode="r")


def load_eval():
    return np.load(os.path.join(TOK, "ts_gpt2c_eval.npy"))


def load_map():
    """compact id -> GPT-2 id (map[0] = 50256 = <|endoftext|>, map[1] = -1 = UNK)."""
    return np.load(os.path.join(TOK, "ts_gpt2c_map.npy"))


def slices(n_index, n_grad, n_val=0, tr=None):
    """(g0, g1, v1): gradient slice [g0, g1) and validation slice [g1, v1), both made of whole stories."""
    tr = load_train() if tr is None else tr
    n_index, n_grad, n_val = int(n_index), int(n_grad), int(n_val)

    def story_start_at_or_after(i):
        j = max(i - 1, 0)
        while True:                                           # first SEP at index >= i-1; the story starts after it
            blk = np.asarray(tr[j:j + 1_000_000])
            if len(blk) == 0:
                raise ValueError("no story start after the requested position")
            hit = np.flatnonzero(blk == SEP)
            if len(hit):
                return j + int(hit[0]) + 1
            j += len(blk)

    def last_story_end_at_or_before(i, lo):
        j = min(i, len(tr))
        while j > lo:                                         # last SEP at index < j
            a = max(lo, j - 1_000_000)
            hit = np.flatnonzero(np.asarray(tr[a:j]) == SEP)
            if len(hit):
                return a + int(hit[-1]) + 1
            j = a
        raise ValueError("slice too small to hold one story")

    g0 = n_index if n_index == 0 else story_start_at_or_after(n_index)
    g1 = last_story_end_at_or_before(g0 + n_grad, g0)
    v1 = last_story_end_at_or_before(g1 + n_val, g1) if n_val else g1
    return g0, g1, v1


def cached_index(n_index, V):
    """escape_lm.build_index over the first n_index compact tokens; cached as one .npy per array in
    data/idx/ts_gpt2c_succ4_<n>/ and returned as read-only memory maps (shared between processes)."""
    d = os.path.join(ROOT, "data", "idx", f"ts_gpt2c_succ4_{int(n_index)}")
    names = [f"a{i}.npy" for i in range(11)]
    if not os.path.exists(os.path.join(d, "done")):
        from escape_lm import build_index
        t0 = time.time()
        IDX = build_index(np.ascontiguousarray(load_train()[:int(n_index)]), V)
        assert len(IDX) == 11
        os.makedirs(d, exist_ok=True)
        for nm, a in zip(names, IDX):
            np.save(os.path.join(d, nm), a)
        open(os.path.join(d, "done"), "w").write("ok")
        print("index built", n_index, "tokens", round(time.time() - t0), "s", round(sum(a.nbytes for a in IDX) / 1e9, 3), "GB", flush=True)
        del IDX
    return [np.load(os.path.join(d, nm), mmap_mode="r") for nm in names]


def story_start_index(stream, sep=SEP):
    """b[p] = index of the first token of the story containing position p; a SEP belongs to the story it ends.
    Position 0 is taken as a story start (true for the slices above; in the eval stream position 0 is a lone SEP)."""
    stream = np.asarray(stream)
    n = len(stream)
    start = np.zeros(n, dtype=bool)
    start[0] = True
    start[1:] = stream[:-1] == sep
    return np.maximum.accumulate(np.where(start, np.arange(n), 0))


def pred_story_start(stream, sep=SEP):
    """bp[t] = first position of the story that contains the token predicted at input position t (p = t + 1);
    for p = len(stream): a new story if the stream ends with SEP, else the last story."""
    stream = np.asarray(stream)
    b = story_start_index(stream, sep)
    return np.append(b[1:], len(stream) if stream[-1] == sep else b[-1]).astype(np.int64)


def lag_sources(stream, K, family, sep=SEP):
    """For every input position t of the stream (the model reads x_t and predicts x_{t+1}):
    src[t]   index of the stream position whose heavy state may be used, -1 if none;
    stale[t] (t + 1) - src[t], the number of tokens from the newest token inside the heavy state to the predicted
             token (1 = the heavy state has seen everything before the predicted token), 0 if none."""
    assert family in ("S", "P", "F") and K >= 1
    stream = np.asarray(stream)
    n = len(stream)
    bp = pred_story_start(stream, sep)
    p = np.arange(1, n + 1, dtype=np.int64)
    if family == "F":                                         # fixed staleness K for every token (measurement only):
        ok = p - K >= bp                                      # the heavy state of the token K places before the predicted one
        src = np.where(ok, p - K, -1)
        return src, np.where(ok, K, 0)
    j = (p - bp) // K
    back = 1 if family == "S" else 2
    ok = j >= back
    src = np.where(ok, bp + (j - back + 1) * K - 1, -1)
    stale = np.where(ok, p - src, 0)
    return src, stale


def story_ids(stream, sep=SEP):
    """index of the story each position belongs to (SEP counted with the story it ends), for a stream that starts
    with a lone SEP (the eval stream): the leading SEP gets id -1, the first story id 0."""
    stream = np.asarray(stream)
    return np.cumsum(np.r_[0, (stream[:-1] == sep).astype(np.int64)]) - 1


def score(bits, ev, story_bytes, keep=None):
    """Bits per byte of an evaluation stream under the three conventions of tinystories_common.split_bits.
    bits[i]: -log2 P(ev[i+1] | ...) for i = 0 .. len(ev)-2 (every token after the leading SEP).
    story_bytes[s]: UTF-8 bytes of story s.  keep: optional boolean mask over stories (strict subset): only
    their tokens are charged and only their bytes are counted.
      excl_first_token   story tokens 2.. only   (the convention of the published-model table; primary here)
      content            every story token, not the end-of-story separator
      incl_end_of_story  everything"""
    ev = np.asarray(ev)
    bits = np.asarray(bits, dtype=np.float64)
    tgt, prev = ev[1:], ev[:-1]
    sid = story_ids(ev)[1:]                                   # story of each target (a SEP target ends story sid)
    is_sep = tgt == SEP
    first = (prev == SEP) & ~is_sep
    rest = ~is_sep & ~first
    sel = np.ones(len(tgt), dtype=bool) if keep is None else np.asarray(keep, dtype=bool)[sid]
    nb = float(np.sum(story_bytes) if keep is None else np.sum(np.asarray(story_bytes)[np.asarray(keep, dtype=bool)]))
    return {"stories": int(len(story_bytes) if keep is None else int(np.sum(keep))), "utf8_bytes": int(nb),
            "tokens_scored_excl_first": int((rest & sel).sum()),
            "bits_per_byte_excl_first_token": float(bits[rest & sel].sum() / nb),
            "bits_per_byte_content": float(bits[~is_sep & sel].sum() / nb),
            "bits_per_byte_incl_end_of_story": float(bits[sel].sum() / nb),
            "bits_per_token_excl_first_token": float(bits[rest & sel].mean()),
            "mean_bits_first_token_of_story": float(bits[first & sel].mean()),
            "mean_bits_end_of_story_token": float(bits[is_sep & sel].mean())}


def eval_meta():
    """evaluation stories: UTF-8 bytes per story and the strict-subset mask (no near-duplicate flag)."""
    D = os.path.join(ROOT, "data", "tinystories")
    st = json.load(open(os.path.join(D, "eval_stories.json")))
    nb = np.array([len(s.encode("utf-8")) for s in st], dtype=np.int64)
    flags = np.array(json.load(open(os.path.join(D, "valid_clean_neardup_flags.json")))[:len(st)], dtype=np.int64)
    return nb, flags == 0


def tap_rows(stream, every=8, sep=SEP):
    """Intermediate-layer ("tap") states are stored only at the positions that can be a lag source for K = 8, 16,
    32: story tokens whose index within the story is every-1 modulo `every`. Returns (rowmap, n_rows): rowmap[t] is
    the row of stream position t in the tap file (rows are numbered in stream order), -1 if t is not stored."""
    stream = np.asarray(stream)
    q = np.arange(len(stream)) - story_start_index(stream, sep)
    qual = (stream != sep) & (q % every == every - 1)
    rowmap = np.where(qual, np.cumsum(qual) - 1, -1)
    return rowmap, int(qual.sum())
