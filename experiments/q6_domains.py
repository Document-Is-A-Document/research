"""Task q6, step 1: the three "new text" domains, tokenised with the BASE tokenizer (TinyStories 8k BPE), each with
added text (up to 5e7 tokens) and an evaluation set that the added text does not contain.

  D1  TinyStoriesV2-GPT4 (same genre, GPT-4 only): added text = V2-train stories that are NOT in the original train
      file (each story once); evaluation = first V2-valid stories that are in neither train file, ~1.5e6 bytes.
  D2  WikiText-103 raw: added text = train paragraphs in file order; evaluation = the test split.
  D3  "new names" inside TinyStories: the most frequent character names are replaced consistently (one fixed mapping)
      by invented names that occur nowhere in the TinyStories files.  Added text = renamed stories from the part of the
      original train stream the base model never saw (after token 260M), WITHOUT the stories that are copies of a story
      the base model read or of an earlier added story (the train file repeats 15% of its stories); evaluation = the
      original 1,891 evaluation stories, renamed (so every number pairs with the original evaluation set).

  python experiments/q6_domains.py
Out: data/q6/{d1,d2,d3}_added.npy, {d1,d2,d3}_eval.npy (uint16 streams; stories: "story SEP story SEP ..." for added
     text, "SEP story SEP ... SEP" for evaluation; WikiText: paragraphs concatenated, no separator),
     data/q6/d3_eval_namemask.npy, d3_origeval_namemask.npy (1 = token is part of a replaced / replaceable name),
     results/q6_domains.json (sizes, bytes per token, duplicate rates, the name mapping).
"""
import glob, hashlib, json, os, re, sys, time
from collections import Counter
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TS = os.path.join(ROOT, "data", "tinystories")
OUT = os.path.join(ROOT, "data", "q6")
os.makedirs(OUT, exist_ok=True)
SEP = "<|endoftext|>"
MAX_ADDED = 50_000_000
EVAL_BYTES = 1_500_000
N_BASE_SEEN = 260_000_000          # train tokens [0, 2e8) are the base index, [2e8, 2.6e8) the base gradient data
t0 = time.time()
tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"))
sep_id = tk.token_to_id(SEP)
R = {"tokenizer": "data/tok/ts_bpe8k_tokenizer.json (TinyStories 8k BPE, the base model's)", "sep_id": sep_id}


def save(path, arr):
    """atomic: a job that has the old file open (memory-mapped) keeps reading the old one."""
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def stories(path, chunk=1 << 26):
    rem = ""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            parts = (rem + buf).split(SEP)
            rem = parts.pop()
            for p in parts:
                p = p.strip()
                if p:
                    yield p
    rem = rem.strip()
    if rem:
        yield rem


def h(s):
    return hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()


def hn(s):                                                   # looser identity: case and whitespace ignored
    return hashlib.blake2b(" ".join(s.lower().split()).encode("utf-8"), digest_size=8).digest()


def encode_stories(it, lead_sep, max_tokens=None):
    out, nbytes, nst, batch, ntok = [np.array([sep_id], dtype=np.uint16)] if lead_sep else [], 0, 0, [], 0

    def flush():
        nonlocal ntok
        for e in tk.encode_batch(batch, add_special_tokens=False):
            out.append(np.asarray(e.ids + [sep_id], dtype=np.uint16)); ntok += len(e.ids) + 1
    for s in it:
        batch.append(s); nbytes += len(s.encode("utf-8")); nst += 1
        if len(batch) == 5000:
            flush(); batch = []
            if max_tokens and ntok >= max_tokens:
                break
    if batch:
        flush()
    arr = np.concatenate(out)
    return arr, nbytes, nst


def log(*a):
    print(*a, round(time.time() - t0), "s", flush=True)


# ---------------------------------------------------------------------------------------------- original TinyStories
ev_orig = json.load(open(os.path.join(TS, "eval_stories.json")))
ev_orig_h, ev_orig_hn = {h(s) for s in ev_orig}, {hn(s) for s in ev_orig}
orig_valid = list(stories(os.path.join(TS, "TinyStories-valid.txt")))
orig_valid_h = {h(s) for s in orig_valid}
words = set()                                                 # every distinct word of the original files, lower-cased
mid, cap, low = Counter(), Counter(), Counter()               # name statistics, from the train file
orig_train_h, orig_train_hn = set(), set()
re_word, re_mid, re_cap = re.compile(r"[A-Za-z]+"), re.compile(r"(?<=[a-z,;] )[A-Z][a-z]+"), re.compile(r"\b[A-Z][a-z]+\b")
n_tr, buf, bufn = 0, [], 0
train_stories_tail = []                                       # stories after the part the base model saw (filled below)
tr_tok = np.load(os.path.join(ROOT, "data", "tok", "ts_bpe8k_train.npy"), mmap_mode="r")
s0 = int((np.asarray(tr_tok[:N_BASE_SEEN]) == sep_id).sum()) + 1   # first story that starts after token 260M
del tr_tok
log("first unseen train story index", s0)


def name_stats(text):
    words.update(w.lower() for w in set(re_word.findall(text)))
    mid.update(re_mid.findall(text)); cap.update(re_cap.findall(text))
    low.update(w for w in re.findall(r"\b[a-z]+\b", text))


tail_bytes = 0
base_read_h = set()                                           # exact + normalised hashes of the stories the base model read
tail_seen = set()
tail_rej = Counter()
for s in stories(os.path.join(TS, "TinyStories-train.txt")):
    a, b = h(s), hn(s)
    orig_train_h.add(a); orig_train_hn.add(b)
    buf.append(s); bufn += len(s)
    if n_tr < s0:
        base_read_h.add(a); base_read_h.add(b)
    elif tail_bytes < MAX_ADDED * 4.6:
        # TinyStories-train.txt repeats 15% of its stories.  A story of the unread part that is a copy of a story the
        # base model read (index or gradient part) is not new text, and a copy of an earlier added story would put
        # fine-tuning text inside the written memory (the leak of M17): both are left out.
        if a in base_read_h or b in base_read_h:
            tail_rej["copy_of_a_story_in_the_part_the_base_model_read"] += 1
        elif b in tail_seen:
            tail_rej["copy_of_an_earlier_added_story"] += 1
        else:
            tail_seen.add(b); tail_rej["kept"] += 1
            train_stories_tail.append(s); tail_bytes += len(s)
    n_tr += 1
    if bufn > (1 << 25):
        name_stats("\n".join(buf)); buf, bufn = [], 0
name_stats("\n".join(buf)); buf = []
words.update(w.lower() for s in orig_valid for w in re_word.findall(s))
log("original train stories", n_tr, "distinct words", len(words))
R["original"] = {"train_stories": n_tr, "valid_stories": len(orig_valid), "eval_stories": len(ev_orig),
                 "distinct_train_stories": len(orig_train_h),
                 "eval_stories_also_in_train_file_exact": int(sum(x in orig_train_h for x in ev_orig_h)),
                 "eval_stories_also_in_train_file_ignoring_case_and_whitespace": int(sum(x in orig_train_hn for x in ev_orig_hn))}

# ------------------------------------------------------------------------------------------------------------- D3
TITLES = set("""Mom Dad Mommy Daddy Mum Mummy Mama Papa Mamma Momma Nana Grandma Grandpa Granny Grandmother Grandfather
Mother Father Mister Miss Mrs Mr Ms Dr Sir Lady King Queen Prince Princess Captain Doctor Farmer Teacher Officer Aunt Uncle
Auntie Santa Claus God Christmas Halloween Easter Thanksgiving Monday Tuesday Wednesday Thursday Friday Saturday Sunday
Mondays Tuesdays Wednesdays Thursdays Fridays Saturdays Sundays January February March April June July August September
October November December English Spanish French Earth Mars America Africa Paris London China India North South East
West""".split())                                              # capitalised, but not character names
K_NAMES = 400
cands = []
for w, c in mid.most_common():
    if c < 300:
        break
    if w in TITLES or len(w) < 3:
        continue
    if low[w.lower()] > 0.05 * cap[w]:                        # also an ordinary word ("Then", "Hope", "Spot" ...)
        continue
    cands.append((w, cap[w]))
cands.sort(key=lambda x: -x[1])
names = [w for w, _ in cands[:K_NAMES]]
rng = np.random.default_rng(20261222)
ONS = ["Z", "V", "K", "Qu", "X", "Dr", "Vr", "Thr", "Zh", "Kr", "Gl", "Br", "Sk", "Y", "W", "N", "R", "T", "H", "F"]
VOW = ["a", "e", "i", "o", "u", "ae", "io", "ou", "y"]
MIDC = ["v", "z", "x", "k", "lm", "rz", "nd", "th", "sk", "rv", "lt", "q", "zz", "dr", "mb", "ng", "ph", "sh"]
END = ["", "x", "k", "n", "th", "z", "l", "sh", "rd", "m"]
invented, seen = [], set()
while len(invented) < len(names):
    w = rng.choice(ONS) + rng.choice(VOW) + rng.choice(MIDC) + rng.choice(VOW) + rng.choice(END)
    if rng.random() < 0.3:
        w = w + rng.choice(["a", "o", "i", "en", "ar"])
    if w.lower() in words or w.lower() in seen or not (5 <= len(w) <= 9):
        continue
    seen.add(w.lower()); invented.append(w)
MAP = dict(zip(names, invented))
re_name = re.compile(r"\b[A-Z][a-z]+\b")
inv_set = set(invented)


def rename(s):
    return re_name.sub(lambda m: MAP.get(m.group(0), m.group(0)), s)


def name_mask(story_list, name_set):
    """token stream "SEP story SEP ... SEP" with a 0/1 mask over tokens that are part of a name in name_set; also the
    number of name occurrences."""
    ids, mask, nocc = [sep_id], [0], 0
    for i in range(0, len(story_list), 2000):
        chunk = story_list[i:i + 2000]
        for s, e in zip(chunk, tk.encode_batch(chunk, add_special_tokens=False)):
            spans = [m.span() for m in re_name.finditer(s) if m.group(0) in name_set]
            nocc += len(spans)
            mk = np.zeros(len(e.ids), dtype=np.uint8)
            if spans:
                off = np.asarray(e.offsets)
                st = np.asarray([a for a, _ in spans]); en = np.asarray([b for _, b in spans])
                j = np.searchsorted(en, off[:, 0], side="right")       # first span ending after the token start
                ok = j < len(st)
                mk[ok] = (st[j[ok]] < off[ok, 1]).astype(np.uint8)
            ids += e.ids + [sep_id]; mask += mk.tolist() + [0]
    return np.asarray(ids, dtype=np.uint16), np.asarray(mask, dtype=np.uint8), nocc


ev3 = [rename(s) for s in ev_orig]
a3, m3, occ3 = name_mask(ev3, inv_set)
a0, m0, occ0 = name_mask(ev_orig, set(names))
ref = np.load(os.path.join(ROOT, "data", "tok", "ts_bpe8k_eval.npy"))
assert np.array_equal(a0, ref), "original evaluation stream is not reproduced"
assert occ3 == occ0
save(os.path.join(OUT, "d3_eval.npy"), a3); save(os.path.join(OUT, "d3_eval_namemask.npy"), m3)
save(os.path.join(OUT, "d3_origeval_namemask.npy"), m0)
nb3 = sum(len(s.encode("utf-8")) for s in ev3)
tail = [s for s in train_stories_tail if h(s) not in ev_orig_h and hn(s) not in ev_orig_hn]
dup3 = len(train_stories_tail) - len(tail)
add3, nba3, nst3 = encode_stories((rename(s) for s in tail), False, MAX_ADDED)
add3_h = {hn(rename(s)) for s in tail[:nst3]}
save(os.path.join(OUT, "d3_added.npy"), add3)
R["d3"] = {"what": "TinyStories with the %d most frequent character names replaced one-to-one by invented names" % len(names),
           "name_rule": "capitalised word seen >= 300 times after a lower-case word or comma in the train file, not a title / "
                        "holiday / place from a fixed list, lower-case form < 5% as frequent; the 400 most frequent",
           "names_top40": names[:40], "invented_top40": invented[:40], "mapping": MAP,
           "invented_names_occurrences_in_original_files": 0,
           "eval": {"stories": len(ev3), "utf8_bytes": nb3, "tokens_incl_separators": int(len(a3)),
                    "content_tokens": int(len(a3) - 1 - len(ev3)), "bytes_per_content_token": nb3 / (len(a3) - 1 - len(ev3)),
                    "name_occurrences": occ3, "name_tokens": int(m3.sum()), "name_tokens_in_original_eval": int(m0.sum()),
                    "stories_with_a_replaced_name": int(sum(any(n in s for n in inv_set) for s in ev3))},
           "added": {"source": "original train stories from story index %d on (after train token 260M, unseen by the base "
                               "model), renamed" % s0, "stories": nst3, "utf8_bytes": nba3, "tokens_incl_separators": int(len(add3)),
                     "bytes_per_content_token": nba3 / (len(add3) - nst3),
                     "candidate_stories_removed_because_identical_to_an_eval_story": dup3,
                     "unread_train_stories_scanned": dict(tail_rej),
                     "eval_stories_found_in_added_text_after_removal": int(sum(hn(s) in add3_h for s in ev3))}}
log("d3", R["d3"]["eval"], R["d3"]["added"])
del train_stories_tail, tail, add3, base_read_h, tail_seen

# ------------------------------------------------------------------------------------------------------------- D1
v2_valid = list(stories(os.path.join(TS, "TinyStoriesV2-GPT4-valid.txt")))
v2_train_h, v2_train_hn, n_v2 = set(), set(), 0
for s in stories(os.path.join(TS, "TinyStoriesV2-GPT4-train.txt")):
    v2_train_h.add(h(s)); v2_train_hn.add(hn(s)); n_v2 += 1
log("v2 train stories", n_v2)
ev1, nb1, rej, ev1_seen = [], 0, Counter(), set()
for s in v2_valid:
    a, b = h(s), hn(s)
    if a in orig_train_h or b in orig_train_hn:
        rej["in_original_train_file"] += 1; continue
    if a in v2_train_h or b in v2_train_hn:
        rej["in_v2_train_file"] += 1; continue
    if a in ev_orig_h or b in ev_orig_hn:
        rej["in_original_eval_set"] += 1; continue
    if b in ev1_seen:
        rej["repeat_of_an_earlier_evaluation_story"] += 1; continue
    ev1_seen.add(b)
    ev1.append(s); nb1 += len(s.encode("utf-8"))
    if nb1 >= EVAL_BYTES:
        break
ev1_h = {hn(s) for s in ev1}
a1, _, _ = encode_stories(ev1, True)
save(os.path.join(OUT, "d1_eval.npy"), a1)
json.dump(ev1, open(os.path.join(OUT, "d1_eval_stories.json"), "w"))
rej_add, add1_seen = Counter(), set()


def d1_added():
    for s in stories(os.path.join(TS, "TinyStoriesV2-GPT4-train.txt")):
        a, b = h(s), hn(s)
        if a in orig_train_h or b in orig_train_hn:
            rej_add["in_original_train_file"] += 1; continue
        if b in ev1_h:
            rej_add["in_d1_eval_set"] += 1; continue
        if a in orig_valid_h or b in ev_orig_hn:
            rej_add["in_original_valid_file"] += 1; continue
        if b in add1_seen:
            rej_add["copy_of_an_earlier_added_story"] += 1; continue
        add1_seen.add(b)
        rej_add["kept"] += 1
        yield s


add1, nba1, nst1 = encode_stories(d1_added(), False, MAX_ADDED)
save(os.path.join(OUT, "d1_added.npy"), add1)
R["d1"] = {"what": "TinyStoriesV2-GPT4 (GPT-4 only; the original mixes GPT-3.5 and GPT-4)",
           "v2_train_stories": n_v2, "v2_valid_stories": len(v2_valid),
           "v2_valid_in_original_valid_exact": int(sum(h(s) in orig_valid_h for s in v2_valid)),
           "eval": {"stories": len(ev1), "utf8_bytes": nb1, "tokens_incl_separators": int(len(a1)),
                    "content_tokens": int(len(a1) - 1 - len(ev1)), "bytes_per_content_token": nb1 / (len(a1) - 1 - len(ev1)),
                    "v2_valid_stories_skipped_before_the_set_was_full": dict(rej),
                    "definition": "first V2-valid stories that are in neither train file and not in the original evaluation set, "
                                  "until 1.5e6 UTF-8 bytes"},
           "added": {"stories": nst1, "utf8_bytes": nba1, "tokens_incl_separators": int(len(add1)),
                     "bytes_per_content_token": nba1 / (len(add1) - nst1),
                     "v2_train_stories_read_until_enough_text": dict(rej_add),
                     "eval_stories_found_in_added_text": 0,
                     "original_eval_stories_found_in_added_text": 0}}
log("d1", R["d1"])
del v2_train_h, v2_train_hn, orig_train_h, orig_train_hn, add1

# ------------------------------------------------------------------------------------------------------------- D2


def wt_lines(split):
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "wikitext", "wikitext-103-raw-v1", f"{split}-*.parquet"))):
        out += pq.read_table(f).column("text").to_pylist()
    return [l for l in out if l]


def encode_lines(ls, max_tokens=None):
    out, nbytes, ntok, nl = [], 0, 0, 0
    for i in range(0, len(ls), 20000):
        for l, e in zip(ls[i:i + 20000], tk.encode_batch(ls[i:i + 20000], add_special_tokens=False)):
            out.append(np.asarray(e.ids, dtype=np.uint16)); ntok += len(e.ids); nbytes += len(l.encode("utf-8")); nl += 1
        if max_tokens and ntok >= max_tokens:
            break
    return np.concatenate(out), nbytes, nl


test = wt_lines("test")
a2, nb2, _ = encode_lines(test)
save(os.path.join(OUT, "d2_eval.npy"), a2)
is_par = lambda l: len(l) >= 100 and not l.strip().startswith("=")
test_par = {hn(l) for l in test if is_par(l)}
train = wt_lines("train")
n_before = len(train)
train = [l for l in train if not (is_par(l) and hn(l) in test_par)]
add2, nba2, nl2 = encode_lines(train, MAX_ADDED)
added_par = {hn(l) for l in train[:nl2] if is_par(l)}
save(os.path.join(OUT, "d2_added.npy"), add2)
R["d2"] = {"what": "WikiText-103 raw (Salesforce/wikitext wikitext-103-raw-v1), non-empty lines concatenated, no separator",
           "eval": {"split": "test", "lines": len(test), "utf8_bytes": nb2, "tokens": int(len(a2)), "bytes_per_token": nb2 / len(a2),
                    "paragraphs_of_100_chars_or_more": len(test_par)},
           "added": {"split": "train, file order", "lines": nl2, "utf8_bytes": nba2, "tokens": int(len(add2)),
                     "bytes_per_token": nba2 / len(add2),
                     "train_paragraphs_removed_because_identical_to_a_test_paragraph": n_before - len(train),
                     "test_paragraphs_found_in_added_text_after_removal": int(len(test_par & added_par))}}
log("d2", R["d2"])
R["reference_bytes_per_content_token_original_eval"] = json.load(open(os.path.join(ROOT, "results", "exp06_tinystories_data.json")))["eval"]["bytes_per_content_token"]
R["seconds"] = time.time() - t0
json.dump(R, open(os.path.join(ROOT, "results", "q6_domains.json"), "w"), indent=1)
print("done", round(R["seconds"]), "s")
