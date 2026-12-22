"""EXP-q2a (worker q2): tokenizers of different vocabulary sizes for TinyStories and token streams of the SAME text.

  python experiments/q2a_tokenizers.py w8k   kind=ref                      the reference 8,192-token tokenizer of 06a
  python experiments/q2a_tokenizers.py wmax  kind=word   vocab=1048576     word-level BPE, as far as the trainer goes
  python experiments/q2a_tokenizers.py pmax  kind=phrase vocab=524288      phrase-level BPE on top of the reference tokens
  python experiments/q2a_tokenizers.py c32k  kind=chunk  vocab=32768 sample_mb=64     plain cross-space byte-level BPE
  python experiments/q2a_tokenizers.py w32k  kind=trunc src=wmax vocab=32768          first merges of a trained tokenizer

kind=word   byte-level BPE exactly as experiments/06a_tinystories_data.py (GPT-2 style ByteLevel pre-tokenizer: a merge
            never crosses a word boundary, so the largest possible token is one word with its leading space).
kind=phrase implementations/phrase_tok.py: every reference token is one symbol and BPE continues on the reference-token
            stream inside sentence-sized pieces, so a new token is a sequence of whole reference tokens: whole words
            and frequent multi-word chunks (" there was a"). ids < 8192 are the reference tokens. Trained on the
            reference tokens of the same 300 MB sample (the first `tokenizer_sample_stories` stories).
kind=chunk  byte-level BPE whose pre-tokenizer cuts only AFTER runs of clause punctuation / newlines
            (split=clause: . ! ? , ; : " newline; split=sentence: . ! ? " newline): the plainest way to let merges cross
            spaces. Its tokens are not word-aligned (a token may end with a space or cut a word).
kind=trunc  the first (vocab - alphabet) merges of tokenizer `src` (BPE training is greedy: identical to training
            `src`'s kind with that vocabulary size; checked for the reference tokenizer, see `truncation_check`).
kind=ref    the 8,192-token tokenizer and streams of 06a, taken as they are.

Streams. The reference split (w7) is  index = ref_train[:2e8], gradient = ref_train[2e8:2.6e8]  (tokens of the
8,192 tokenizer). kind=ref and kind=phrase use EXACTLY that text (a phrase tokenisation is a coarsening of the
reference stream, so it is computed from it). kind=word / chunk re-tokenise the text file, cut at story boundaries:
  index = stories [0, K_I), gradient = stories [K_I, K_G),  K_I / K_G = number of stories that end inside the first
  2e8 / 2.6e8 reference tokens (the story straddling a cut goes whole to the later part: < 1 story of difference).
Layout as 06a:  train streams = story SEP story SEP ...,  eval = SEP story SEP ... SEP.  uint16 if the vocabulary
fits, else uint32.
Out: data/tok/q2_<NAME>_tokenizer.json, data/tok/q2_<NAME>_{index,grad,eval}.npy, data/tok/q2_<NAME>_toklen.npy
     (UTF-8 byte length of every token id), results/expq2_tok_<NAME>.json
"""
import json, os, resource, sys, time
import numpy as np
from tokenizers import Tokenizer, Regex, models, pre_tokenizers, decoders, trainers

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import phrase_tok as pt  # noqa: E402

D = os.path.join(ROOT, "data", "tinystories")
TOK = os.path.join(ROOT, "data", "tok")
SEP = "<|endoftext|>"
N_INDEX_REF, N_GRAD_REF = 200_000_000, 60_000_000
SPLITS = {"clause": r"[.!?,;:\"\n]+", "sentence": r"[.!?\"\n]+"}


def stories(path, chunk=1 << 26, limit_bytes=None):
    """yield stripped, non-empty stories of a TinyStories text file (identical to 06a)."""
    rem, read = "", 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            read += len(buf)
            parts = (rem + buf).split(SEP)
            rem = parts.pop()
            for p in parts:
                p = p.strip()
                if p:
                    yield p
            if limit_bytes and read >= limit_bytes:
                return
    rem = rem.strip()
    if rem:
        yield rem


def ref_info():
    return json.load(open(os.path.join(ROOT, "results", "exp06_tinystories_data.json")))


def reference_cuts():
    """(K_I, K_G, reference tokens in stories [0,K_I), in stories [0,K_G)) from the reference stream."""
    tr = np.load(os.path.join(TOK, "ts_bpe8k_train.npy"), mmap_mode="r")
    seps = np.flatnonzero(np.asarray(tr[:N_INDEX_REF + N_GRAD_REF]) == ref_info()["sep_id"])
    k_i = int(np.searchsorted(seps, N_INDEX_REF, "left"))
    k_g = len(seps)
    return k_i, k_g, int(seps[k_i - 1]) + 1, int(seps[k_g - 1]) + 1


def make_tokenizer(kind, split):
    tk = Tokenizer(models.BPE())
    if kind == "word":
        tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    else:
        tk.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(SPLITS[split]), behavior="merged_with_previous"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tk.decoder = decoders.ByteLevel()
    return tk


def meta_path(name):
    return os.path.join(ROOT, "results", f"expq2_tok_{name}.json")


if __name__ == "__main__":
    NAME = sys.argv[1]
    A = dict(kind="word", vocab=32768, sample_mb=300, min_frequency=0, split="clause", src="", check_ref=0, streams=1)
    for kv in sys.argv[2:]:
        k, v = kv.split("=", 1)
        A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
    t0 = time.time()
    RI = ref_info()
    ref = Tokenizer.from_file(os.path.join(TOK, "ts_bpe8k_tokenizer.json"))
    V0, ref_sep = ref.get_vocab_size(), RI["sep_id"]
    ref_strs = [ref.id_to_token(i) for i in range(V0)]
    ref_toklen = np.array([0 if i == ref_sep else len(s) for i, s in enumerate(ref_strs)], dtype=np.int32)
    k_i, k_g, ref_tok_i, ref_tok_g = reference_cuts()
    info = {"name": NAME, "args": A}
    tk_path = os.path.join(TOK, f"q2_{NAME}_tokenizer.json")
    train_txt = os.path.join(D, "TinyStories-train.txt")
    kind = A["kind"]
    if kind == "trunc":
        src_meta = json.load(open(meta_path(A["src"])))
        kind = src_meta["kind"]
        info.update(truncated_from=A["src"], split_arg=src_meta["args"]["split"], sample_mb=src_meta["args"]["sample_mb"])
        A["split"] = src_meta["args"]["split"]
        tk = pt.truncate(os.path.join(TOK, f"q2_{A['src']}_tokenizer.json"), int(A["vocab"]), tk_path)
        if kind == "word" and int(A["vocab"]) == V0:        # the truncation must be the reference tokenizer itself
            info["truncation_check"] = {"same_vocabulary_as_reference_tokenizer": tk.get_vocab() == ref.get_vocab()}
            assert info["truncation_check"]["same_vocabulary_as_reference_tokenizer"]
    elif kind == "ref":
        tk = ref
        tk.save(tk_path)
    elif os.path.exists(tk_path):
        tk = Tokenizer.from_file(tk_path)
        info["tokenizer_loaded_from_file"] = True
    elif kind == "phrase":
        tr = np.load(os.path.join(TOK, "ts_bpe8k_train.npy"), mmap_mode="r")
        n_s = RI["tokenizer_sample_stories"]                # the stories of the 300 MB sample the reference was trained on
        seps = np.flatnonzero(np.asarray(tr[:120_000_000]) == ref_sep)[:n_s]
        assert len(seps) == n_s
        a, strs = 0, []
        for b in seps:
            strs.append(pt.ids_to_str(tr[a:b])); a = int(b) + 1
        end_ids = pt.sentence_end_ids(ref, skip=(ref_sep,))
        info.update(tokenizer_sample_stories=n_s, tokenizer_sample_reference_tokens=int(seps[-1]) + 1 - n_s,
                    sentence_end_reference_tokens=[ref_strs[i] for i in end_ids])
        print("phrase BPE on", info["tokenizer_sample_reference_tokens"], "reference tokens", round(time.time() - t0), "s", flush=True)
        tk = pt.train(strs, V0, int(A["vocab"]), end_ids, int(A["min_frequency"]))
        tk.save(tk_path)
        info.update(tokenizer_train_seconds=time.time() - t0,
                    tokenizer_train_peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
        del strs
    else:
        tk = make_tokenizer(kind, A["split"])
        sample = list(stories(train_txt, limit_bytes=int(A["sample_mb"]) << 20))
        tk.train_from_iterator(sample, trainers.BpeTrainer(
            vocab_size=int(A["vocab"]), min_frequency=int(A["min_frequency"]),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=[SEP], show_progress=False))
        tk.save(tk_path)
        info.update(tokenizer_sample_stories=len(sample), tokenizer_train_seconds=time.time() - t0,
                    tokenizer_train_peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
        del sample
    info["kind"] = kind
    V = tk.get_vocab_size()
    if kind == "phrase":
        sep_id = ref_sep
        exp = pt.expansions(tk, V0)
        strs_all = ["".join(ref_strs[j] for j in e) for e in exp]          # byte-level string of every token
        strs_all[sep_id] = SEP
        toklen = np.array([int(ref_toklen[e].sum()) for e in exp], dtype=np.int32)
        n_base = np.array([len(e) for e in exp], dtype=np.int32)
        del exp
    else:
        sep_id = tk.token_to_id(SEP)
        strs_all = [tk.id_to_token(i) for i in range(V)]
        toklen = np.array([0 if i == sep_id else len(s) for i, s in enumerate(strs_all)], dtype=np.int32)
    dt = np.uint16 if V <= 65536 else np.uint32
    np.save(os.path.join(TOK, f"q2_{NAME}_toklen.npy"), toklen)
    info.update(vocab=V, vocab_requested=int(A["vocab"]) if A["kind"] != "ref" else V, sep_id=sep_id, dtype=np.dtype(dt).name,
                trainer_stopped_before_requested_size=bool(A["kind"] != "ref" and V < int(A["vocab"])))
    if kind in ("word", "chunk", "phrase") and A["kind"] != "trunc" and "tokenizer_loaded_from_file" not in info:
        J = json.load(open(tk_path, encoding="utf-8"))
        info["merges"] = len(J["model"]["merges"])
        del J
    print("tokenizer", NAME, kind, V, "tokens;", round(time.time() - t0), "s", flush=True)
    if not int(A["streams"]):
        info["seconds"] = time.time() - t0
        json.dump(info, open(meta_path(NAME), "w"), indent=1, ensure_ascii=False)
        sys.exit(0)

    def encode_text(it, lead_sep, n_max=None, cut=None):
        """text stories -> list of streams (a new stream starts at story index `cut`), bytes and stories per stream."""
        outs, nb, ns = [[np.array([sep_id], dtype=dt)] if lead_sep else []], [0], [0]
        batch, nst = [], 0

        def flush():
            for e in tk.encode_batch(batch, add_special_tokens=False):
                outs[-1].append(np.asarray(e.ids + [sep_id], dtype=dt))
        for s in it:
            if cut is not None and nst == cut:
                flush(); batch = []
                outs.append([]); nb.append(0); ns.append(0)
            batch.append(s); nb[-1] += len(s.encode("utf-8")); ns[-1] += 1; nst += 1
            if len(batch) == 20000:
                flush(); batch = []
                if nst % 200000 == 0:
                    print(nst, "stories", round(time.time() - t0), "s", flush=True)
            if n_max is not None and nst == n_max:
                break
        if batch:
            flush()
        return [np.concatenate(o) for o in outs], nb, ns

    # ---- evaluation stories: stream, bytes per token, exact round trip ------------------------------------------------
    ev = json.load(open(os.path.join(D, "eval_stories.json")))
    ref_ev = np.load(os.path.join(TOK, "ts_bpe8k_eval.npy"))
    nbytes = RI["eval"]["utf8_bytes_story_text"]
    if kind == "phrase":
        arr = pt.encode_stream(tk, ref_ev, ref_sep, dt)
        back = np.concatenate([pt.str_to_ids(tk.id_to_token(int(i))) for i in arr[:20000]])   # expansion = reference stream
        bad = int(not (back == ref_ev[:len(back)]).all())
    elif kind == "ref":
        arr, bad = ref_ev.astype(dt), 0
    else:
        (arr,), (nb_,), _ = encode_text(ev, True)
        assert nb_ == nbytes
        bad = 0
        for s, e in zip(ev[:400], tk.encode_batch(ev[:400], add_special_tokens=False)):
            bad += tk.decode(e.ids, skip_special_tokens=False) != s
    np.save(os.path.join(TOK, f"q2_{NAME}_eval.npy"), arr)
    content = arr[arr != sep_id]
    info["eval"] = {"stories": int((arr == sep_id).sum()) - 1, "utf8_bytes_story_text": nbytes,
                    "tokens_incl_separators": int(len(arr)), "content_tokens": int(len(content)),
                    "bytes_per_content_token": nbytes / len(content), "sum_token_byte_lengths": int(toklen[content].sum()),
                    "round_trip_failures": int(bad), "distinct_tokens": int(len(np.unique(content)))}
    assert info["eval"]["sum_token_byte_lengths"] == nbytes, "token byte lengths do not add up to the story bytes"
    assert bad == 0 and info["eval"]["stories"] == RI["eval"]["stories"], "tokenizer does not round-trip"
    print("eval", info["eval"], flush=True)
    if int(A["streams"]) == 2:                               # streams=2: evaluation stream and bytes per token only
        info["seconds"] = time.time() - t0
        json.dump(info, open(meta_path(NAME), "w"), indent=1, ensure_ascii=False)
        sys.exit(0)

    # ---- index and gradient streams -------------------------------------------------------------------------------
    tr = np.load(os.path.join(TOK, "ts_bpe8k_train.npy"), mmap_mode="r")
    if kind in ("ref", "phrase") and not int(A["check_ref"]):
        info["split"] = "reference split, exactly: index = text of ref_train[:2e8], gradient = text of ref_train[2e8:2.6e8]"
        pr = lambda j: print(j, "stories", round(time.time() - t0), "s", flush=True) if j % 200000 < 20000 else None
        if kind == "ref":
            idx_arr = np.ascontiguousarray(tr[:N_INDEX_REF]); grad_arr = np.ascontiguousarray(tr[N_INDEX_REF:N_INDEX_REF + N_GRAD_REF])
        else:
            idx_arr = pt.encode_stream(tk, tr[:N_INDEX_REF], ref_sep, dt, progress=pr)
            grad_arr = pt.encode_stream(tk, tr[N_INDEX_REF:N_INDEX_REF + N_GRAD_REF], ref_sep, dt, progress=pr)
        for nm, a, r in (("index", idx_arr, tr[:N_INDEX_REF]), ("grad", grad_arr, tr[N_INDEX_REF:N_INDEX_REF + N_GRAD_REF])):
            b, s = int(toklen[a].sum()), int((a == sep_id).sum())
            assert b == int(ref_toklen[np.asarray(r)].sum())
            info[nm] = {"separators": s, "utf8_bytes_story_text": b, "tokens_incl_separators": int(len(a)),
                        "bytes_per_content_token": b / (len(a) - s)}
    else:
        (idx_arr, grad_arr), nb, ns = encode_text(stories(train_txt), False, n_max=k_g, cut=k_i)
        assert ns == [k_i, k_g - k_i], ns
        info["split"] = "story-aligned: index = stories [0,K_I), gradient = stories [K_I,K_G)"
        info.update(stories_index=k_i, stories_gradient=k_g - k_i, reference_tokens_in_index_stories=ref_tok_i,
                    reference_tokens_in_gradient_stories=ref_tok_g - ref_tok_i)
        for nm, a, b, s in (("index", idx_arr, nb[0], ns[0]), ("grad", grad_arr, nb[1], ns[1])):
            assert int(toklen[a].sum()) == b
            info[nm] = {"separators": s, "utf8_bytes_story_text": b, "tokens_incl_separators": int(len(a)),
                        "bytes_per_content_token": b / (len(a) - s)}
        if kind == "ref":                                    # check_ref=1: the text pipeline must reproduce the reference stream
            ok = (len(idx_arr) == ref_tok_i and bool((idx_arr == tr[:ref_tok_i]).all())
                  and len(grad_arr) == ref_tok_g - ref_tok_i and bool((grad_arr == tr[ref_tok_i:ref_tok_g]).all()))
            info["story_aligned_streams_equal_reference_stream"] = ok
            assert ok
    if not (kind == "ref" and int(A["check_ref"])):
        np.save(os.path.join(TOK, f"q2_{NAME}_index.npy"), idx_arr)
        np.save(os.path.join(TOK, f"q2_{NAME}_grad.npy"), grad_arr)
    # ---- vocabulary statistics ------------------------------------------------------------------------------------
    cnt = np.bincount(idx_arr, minlength=V)
    cnt[sep_id] = 0
    ev_cnt = np.bincount(content, minlength=V)
    multi = np.array([("\u0120" in s[1:]) for s in strs_all])            # a space after the first byte: more than one word
    multi[sep_id] = False
    order = np.argsort(-cnt)
    n_tok = int(cnt.sum())
    show = lambda s: s.replace("\u0120", " ").replace("\u010a", "\\n")
    info["vocab_stats"] = {
        "tokens_that_occur_in_index_text": int((cnt > 0).sum()),
        "tokens_that_occur_10_or_more_times_in_index_text": int((cnt >= 10).sum()),
        "tokens_that_occur_100_or_more_times_in_index_text": int((cnt >= 100).sum()),
        "eval_content_tokens_never_seen_in_index_text": int(ev_cnt[cnt == 0].sum()),
        "eval_distinct_tokens_never_seen_in_index_text": int(((ev_cnt > 0) & (cnt == 0)).sum()),
        "share_of_index_tokens_spanning_several_words": float(cnt[multi].sum() / n_tok),
        "share_of_index_bytes_in_tokens_spanning_several_words": float((cnt[multi] * toklen[multi]).sum() / (cnt * toklen).sum()),
        "multi_word_tokens_in_vocabulary": int(multi.sum()),
        "max_token_bytes": int(toklen.max()), "mean_token_bytes_over_vocabulary": float(toklen.mean()),
        "unigram_entropy_bits_per_token_index_text": float(-(cnt[cnt > 0] / n_tok * np.log2(cnt[cnt > 0] / n_tok)).sum()),
        "most_frequent_multi_word_tokens": [show(strs_all[i]) for i in order if multi[i]][:30],
        "last_tokens_of_the_vocabulary": [show(s) for s in strs_all[-12:]],
        "index_count_of_last_tokens_of_the_vocabulary": [int(c) for c in cnt[-12:]]}
    if kind == "phrase":
        info["vocab_stats"]["mean_reference_tokens_per_token_index_text"] = float((cnt * n_base).sum() / n_tok)
    info["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    info["seconds"] = time.time() - t0
    print({k: v for k, v in info.items() if k not in ("vocab_stats", "sentence_end_reference_tokens")}, flush=True)
    print(info["vocab_stats"], flush=True)
    json.dump(info, open(meta_path(NAME), "w"), indent=1, ensure_ascii=False)
