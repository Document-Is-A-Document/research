"""Scoring, gates and cost model for the two-exit models of gated_lm.py (worker q1).

score_stream(model, arr, T)   exact per-position log-probabilities of both exits + cheap gate features, every token of
                              a stream scored once with the windowing of experiments/06d (windows of T, stride T/2,
                              second half scored; a last window covers the tail)
gate_features(S)              the context-only feature matrix a gate may look at
madds(...)                    multiply-adds per token of each path (the hardware-independent cost)
"""
import json, os
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def windows(n, T):
    """window starts and first scored offset per window, for n targets (06d's evaluate)."""
    half = T // 2
    starts = list(range(0, n - T + 1, half))
    lo = [0 if s == 0 else half for s in starts]
    covered = starts[-1] + T
    if covered < n:
        starts.append(n - T); lo.append(covered - (n - T))
    return starts, lo


@torch.no_grad()
def score_stream(model, arr, T, batch=64, limit=0, mask_fn=None, hidden=True):
    """arr: 1-d token stream. Target i is arr[i+1], scored in a window as in 06d. Returns a dict of numpy arrays
    with one row per target (K = number of exits, cheap exit first):
      lp [n,K] nat log P(target);  ok_exact, ok_head [n,K] greedy token == target (exact greedy / head-only greedy)
      need_tail [n,K] (P(ESC) > best candidate: exact greedy must evaluate the tail);  tail_wins [n,K]
      in_sl [n];  lp1, lp2, lpesc, ent [n,K]: log-prob of the best and second candidate, of ESC, entropy (nats) of
      the (m+1)-way head;  feat0, feat1, lev0, lev1: log share and context order of the first two candidates;
      nlev [n,4]: candidates per context order;  x, y: the current token and the target;  pos: position in the window;
      tok_exact [n,K]: the exact-greedy token of each exit;  full [n]: the gate pattern used (if mask_fn was given);
      hc [n,d] float16: the cheap exit's hidden state (if hidden and K == 2).
    mask_fn(model, x, sl) -> full_mask [B,T] for models whose full exit depends on the gate pattern (kv="mix")."""
    was_training = model.training
    model.eval()
    arr = torch.from_numpy(np.asarray(arr).astype(np.int64))
    if limit:
        arr = arr[:limit]
    n = len(arr) - 1
    starts, los = windows(n, T)
    K = model.exits
    out = {k: np.zeros((n, K), dtype=np.float32) for k in ("lp", "lp1", "lp2", "lpesc", "ent")}
    out.update({k: np.zeros((n, K), dtype=bool) for k in ("ok_exact", "ok_head", "need_tail", "tail_wins")})
    out.update(in_sl=np.zeros(n, dtype=bool), feat0=np.zeros(n, dtype=np.float32), feat1=np.zeros(n, dtype=np.float32),
               lev0=np.zeros(n, dtype=np.int8), lev1=np.zeros(n, dtype=np.int8), nlev=np.zeros((n, 4), dtype=np.int8),
               pos=np.zeros(n, dtype=np.int16), full=np.zeros(n, dtype=bool), tok_exact=np.zeros((n, K), dtype=np.int16))
    if hidden and K == 2:
        out["hc"] = np.zeros((n, model.d), dtype=np.float16)
    for b in range(0, len(starts), batch):
        st, lo = starts[b:b + batch], los[b:b + batch]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        sl = model.shortlists(x)
        fm = mask_fn(model, x, sl) if mask_fn is not None else None
        lp, D = model(x, y, fm, diag=True, sl=sl)
        ok_e = D["exact_tok"] == y[..., None]; ok_h = D["head_tok"] == y[..., None]
        nlev = torch.stack([(D["lev"] == j).sum(-1) for j in range(4)], -1)
        for i, (s, l) in enumerate(zip(st, lo)):
            sl_ = slice(s + l, s + T)
            out["lp"][sl_] = lp[i, l:].numpy()
            for k, v in (("lp1", D["lp1"]), ("lp2", D["lp2"]), ("lpesc", D["lpesc"]), ("ent", D["ent"]), ("ok_exact", ok_e),
                         ("ok_head", ok_h), ("need_tail", D["need_tail"]), ("tail_wins", D["tail_wins"]), ("in_sl", D["in_sl"]),
                         ("nlev", nlev), ("tok_exact", D["exact_tok"])):
                out[k][sl_] = v[i, l:].numpy()
            out["feat0"][sl_] = D["feat"][i, l:, 0].numpy(); out["feat1"][sl_] = D["feat"][i, l:, 1].numpy()
            out["lev0"][sl_] = D["lev"][i, l:, 0].numpy(); out["lev1"][sl_] = D["lev"][i, l:, 1].numpy()
            out["pos"][sl_] = np.arange(l, T)
            if fm is not None:
                out["full"][sl_] = fm[i, l:].numpy()
            if "hc" in out:
                out["hc"][sl_] = D["hidden"][i, l:, 0].numpy().astype(np.float16)
    out["x"] = arr[:-1].numpy().astype(np.int16); out["y"] = arr[1:].numpy().astype(np.int16)
    if was_training:
        model.train()
    return out


def bits_summary(lp_nat, S, sep_id, nbytes):
    """bits/byte conventions of tinystories_common.split_bits for one column of log-probabilities."""
    import tinystories_common as tc
    return tc.split_bits(lp_nat, S["y"], sep_id, nbytes, S["x"])


def conv_masks(S, sep_id):
    """masks of the scoring conventions: content tokens, story tokens 2.. (the convention of the comparison table)."""
    is_sep = S["y"] == sep_id
    first = (S["x"] == sep_id) & ~is_sep
    return ~is_sep, ~is_sep & ~first


# ------------------------------------------------------------------- duplicate audit: clean / strict subsets
FLAGS_FILE = os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")
SUBSET_NOTE = {"all": "CONTAMINATED: all 1,891 evaluation stories; 602 of them are verbatim in the train file (502 inside the index slice)",
               "clean": "the 1,289 evaluation stories that are not in the train file (dup = 0); headline",
               "strict": "the 1,133 clean stories that also do not share their first 120 characters with a train story (dup = 0, near = 0)"}


def eval_subsets(S, sep_id):
    """Subsets of the targets of the ORIGINAL TinyStories evaluation stream for the data contamination notice of
    experiments/tasks/COMMON.md (flags: results/tinystories_eval_v1_flags.json, one per story, in order).
    Returns {"all" | "clean" | "strict": (mask over targets, UTF-8 bytes of the stories of the subset)}.
    A target belongs to the story it is a token of (the separator that ends a story belongs to that story)."""
    fl = json.load(open(FLAGS_FILE))
    story = np.cumsum(S["x"] == sep_id) - 1                     # stream = SEP story SEP story ... SEP
    assert story.min() == 0 and story.max() == fl["stories"] - 1, "not the original evaluation stream"
    dup, near = np.asarray(fl["dup"])[story], np.asarray(fl["near"])[story]
    return {"all": (np.ones(len(story), dtype=bool), fl["utf8_bytes"]), "clean": (dup == 0, fl["bytes_clean"]),
            "strict": ((dup == 0) & (near == 0), fl["bytes_strict"])}


def sub(S, mask):
    """rows of a score dump selected by a mask over targets."""
    n = len(S["y"])
    return {k: (v[mask] if isinstance(v, np.ndarray) and v.shape[:1] == (n,) else v) for k, v in S.items()}


def exit_summary(S, k, sep_id=None, nbytes=0):
    """summary numbers of exit k on a score dump (TinyStories conventions when sep_id is given)."""
    import tinystories_common as tc
    if sep_id is not None and sep_id >= 0:
        e = tc.split_bits(S["lp"][:, k], S["y"], sep_id, nbytes if nbytes else 1, S["x"])
        if not nbytes:
            e = {kk: vv for kk, vv in e.items() if "byte" not in kk}
        cont = S["y"] != sep_id
    else:
        bits = -S["lp"][:, k].astype(np.float64) / np.log(2)
        e = {"tokens_scored": int(len(bits)), "bits_per_token_all": float(bits.mean()), "bits_per_byte": float(bits.sum() / nbytes) if nbytes else None}
        cont = np.ones(len(bits), dtype=bool)
    e.update(top1_acc_exact_greedy_all=float(S["ok_exact"][:, k].mean()), top1_acc_exact_greedy_content=float(S["ok_exact"][cont, k].mean()),
             top1_acc_head_only_greedy_content=float(S["ok_head"][cont, k].mean()), mean_p_escape=float(np.exp(S["lpesc"][:, k]).mean()),
             frac_positions_greedy_needs_tail=float(S["need_tail"][:, k].mean()), frac_positions_tail_wins=float(S["tail_wins"][:, k].mean()),
             mean_top_candidate_prob=float(np.exp(S["lp1"][:, k]).mean()))
    return e


def run_summary(S, exit_names, sep_id=None, nbytes=0):
    """{exit name: exit_summary, 'true_token_in_shortlist', gain of the full exit} for a score dump."""
    E = {en: exit_summary(S, k, sep_id, nbytes) for k, en in enumerate(exit_names)}
    E["true_token_in_shortlist"] = float(S["in_sl"].mean())
    if len(exit_names) == 2:
        dl = (S["lp"][:, 1] - S["lp"][:, 0]).astype(np.float64) / np.log(2)
        E["mean_gain_of_full_exit_bits"] = float(dl.mean()); E["frac_positions_full_exit_better"] = float((dl > 0).mean())
    return E


# --------------------------------------------------------------------------------------------- cost model
def madds(d, L, m, V, kv="std", exit_layer=0, exits=2, cmlp=0, ema=0):
    """multiply-adds per token by path (attention over the cache ignored, as elsewhere in the repository).
      always : paid at every position (cheap head; layers below the exit layer)
      skip   : extra at a position that takes the cheap exit (keys/values owed to later positions)
      full   : extra at a position that takes the full exit (remaining layers + second head evaluation)
      tail   : one full-vocabulary product (paid when exact greedy needs the tail)"""
    head = (m + 1) * d
    layer = 12 * d * d if kv == "std" else 10 * d * d          # static keys/values: no W_k, W_v product
    if exits == 1:
        return {"always": L * layer + head + ema * d, "skip": 0, "full": 0, "tail": V * d}
    always = head + exit_layer * layer + 2 * d * cmlp + ema * d   # cheap head, layers below the exit, the cheap exit's MLP, the decay of the trigger averages
    if kv == "std":
        skip = 2 * d * d * (1 if L > exit_layer else 0)        # keys/values of the first skipped layer (exact)
        if L - exit_layer > 1:
            skip = None                                        # deeper skipped layers would need approximate k/v
    else:
        skip = 0
    full = (L - exit_layer) * layer + head
    return {"always": always, "skip": skip, "full": full, "tail": V * d}


# ------------------------------------------------------------------------------------------------- gates
SCALAR_FEATURES = ("lp1", "lp2", "p1", "p2", "pesc", "ent", "feat0", "feat1", "share0", "lev0_0", "lev0_1", "lev0_2", "lev0_3",
                   "n3", "n2", "n1", "margin")


def gate_features(S, k=0):
    """context-only features of exit k's head and of the count index: [n, len(SCALAR_FEATURES)] float32.
    None of them looks at the target."""
    lp1, lp2, lpe, ent = S["lp1"][:, k], S["lp2"][:, k], S["lpesc"][:, k], S["ent"][:, k]
    lev0 = S["lev0"].astype(np.int64)
    cols = [lp1, lp2, np.exp(lp1), np.exp(lp2), np.exp(lpe), ent, S["feat0"], S["feat1"], np.exp(S["feat0"])]
    cols += [(lev0 == j).astype(np.float32) for j in range(4)]
    cols += [S["nlev"][:, 3] / 64.0, S["nlev"][:, 2] / 64.0, S["nlev"][:, 1] / 64.0, lp1 - lp2]
    return np.stack([np.asarray(c, dtype=np.float32) for c in cols], 1)


def load_model(name, IDX=None):
    """rebuild the model of results/q1_<name>.json from data/ckpt/q1_<name>.pt."""
    import tinystories_common as tc
    from gated_lm import GatedHead
    meta = json.load(open(os.path.join(ROOT, "results", f"q1_{name}.json")))
    A = meta["args"]
    V = meta["vocab"]
    if IDX is None:
        IDX = tc.cached_index(int(A["n_index"]), V) if A.get("data", "ts") == "ts" else None
    model = GatedHead(V, int(A["d"]), int(A["L"]), int(A["T"]), int(A["m"]), IDX, bool(int(A["prior"])), exits=int(A["exits"]),
                      exit_layer=int(A["exit_layer"]), kv=A["kv"], cemb=int(A["cemb"]), cctx=int(A["cctx"]), clev=int(A["clev"]),
                      summ=int(A.get("summ", 0)), cema=int(A.get("cema", 0)), fema=int(A.get("fema", 0)), cmlp=int(A.get("cmlp", 0)))
    model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"q1_{meta.get('checkpoint', name)}.pt"), map_location="cpu"))
    model.comb_alpha = float(meta.get("comb_alpha", 1.0))       # combined head at full positions (experiments/q1i_combine.py)
    return model.eval(), meta


def head_features(head, feat, lev):
    """gate_features of one head: head [N, m+1] log-probabilities (torch), feat, lev [N, m] (torch) -> [N, NF] numpy."""
    m = feat.shape[-1]
    head = head.detach()
    top2 = head[:, :m].topk(2, -1).values
    S = {"lp1": top2[:, :1].numpy(), "lp2": top2[:, 1:2].numpy(), "lpesc": head[:, m:].numpy(),
         "ent": (-(head.exp() * head).sum(-1, keepdim=True)).numpy(), "feat0": feat[:, 0].numpy(), "feat1": feat[:, 1].numpy(),
         "lev0": lev[:, 0].numpy(), "nlev": torch.stack([(lev == j).sum(-1) for j in range(4)], -1).numpy()}
    return gate_features(S, 0)


def features_from_diag(D, k=0):
    """gate_features for the diagnostics dict of GatedHead.forward(diag=True): [B*T, NF] (row-major)."""
    m = D["feat"].shape[-1]
    return head_features(D["head"][:, :, k].reshape(-1, m + 1), D["feat"].reshape(-1, m), D["lev"].reshape(-1, m))


@torch.no_grad()
def scan_ref(model, x, sl, gate):
    """PyTorch reference of GatedHead.scan_gate (summ=1): the gate evaluated left to right, one position at a time.
    Returns (full_mask [B,T] bool tensor, scores [B,T])."""
    cand, feat, lev = sl
    B, T_ = x.shape
    he, h = model.streams(x)
    hf = model.lm.nf(h)
    base = model.cheap_base(x, he, lev[..., 0])
    g = torch.zeros(B, T_, dtype=torch.bool); sc = np.zeros((B, T_))
    for t in range(T_):
        hc = model.cheap_out(base[:, t] + model.summary_terms(hf[:, :t + 1], g[:, :t + 1])[:, t])   # reads gates < t only
        head = model.head_logprobs(torch.stack([hc, hc], 1), cand[:, t], feat[:, t], lev[:, t])[:, 0]
        s_ = gate.score_arrays(head_features(head, feat[:, t], lev[:, t]), x[:, t].numpy())
        sc[:, t] = s_
        g[:, t] = torch.from_numpy(np.asarray(gate.decide(s_)))
    return g, sc


class Gate:
    """A deterministic gate on cheap, context-only features of the cheap exit (exit 0). True = run the core.
      kind "top"    : full iff log P_cheap(best candidate) < thr          (threshold on the cheap head's top probability)
      kind "always" / "never"
      kind "net"    : full iff score > thr, score = w2 . relu(W1 f~ + b1) + b2 + tokbias[token], f~ = (f - mu) / sd,
                      f = gate_features (one hidden unit: no relu, i.e. a linear gate). net = dict of those arrays."""

    def __init__(self, kind, thr=0.0, net=None):
        assert kind in ("top", "always", "never", "net")
        self.kind, self.thr, self.net = kind, float(thr), net

    def score_arrays(self, F, tok):
        """gate score (higher = more need for the core) from a feature matrix [n, NF] and the current tokens [n]."""
        if self.kind == "top":
            return -F[:, 0].astype(np.float64)
        if self.kind == "always":
            return np.full(len(F), np.inf)
        if self.kind == "never":
            return np.full(len(F), -np.inf)
        P = self.net
        Z = ((F.astype(np.float64) - P["mu"]) / P["sd"]) @ np.asarray(P["W1"], dtype=np.float64).T + P["b1"]
        if np.asarray(P["W1"]).shape[0] > 1:
            Z = np.maximum(Z, 0.0)
        s = Z @ np.asarray(P["w2"], dtype=np.float64) + float(P["b2"])
        if P.get("tokbias") is not None:
            s = s + np.asarray(P["tokbias"], dtype=np.float64)[np.asarray(tok, dtype=np.int64)]
        return s

    def decide(self, score):
        return score > (-self.thr if self.kind == "top" else self.thr)

    def scores(self, S):
        """scores for a score_stream dump."""
        return self.score_arrays(gate_features(S, 0), S["x"])

    @torch.no_grad()
    def pattern(self, model, x, sl=None, return_scores=False):
        """gate decisions for every position of x [B,T] (bool tensor). The cheap exit (exit_layer=0) does not depend on
        the gate pattern, so one extra forward pass gives the features."""
        if self.kind in ("always", "never"):
            g = torch.full(x.shape, self.kind == "always")
            return (g, np.full(x.shape, np.inf if self.kind == "always" else -np.inf)) if return_scores else g
        sl = sl if sl is not None else model.shortlists(x)
        if getattr(model, "summ", 0):
            g, sc = scan_ref(model, x, sl, self)
            return (g, sc) if return_scores else g
        fm0 = torch.zeros(x.shape, dtype=torch.bool) if model.kv == "mix" else None
        _, D = model(x, torch.zeros_like(x), fm0, diag=True, sl=sl)
        sc = self.score_arrays(features_from_diag(D, 0), x.reshape(-1).numpy())
        g = torch.from_numpy(self.decide(sc)).view(x.shape)
        return (g, sc.reshape(x.shape)) if return_scores else g

    def mask_fn(self):
        """mask_fn for score_stream: the gate pattern of a window batch, for models whose exits depend on it
        (kv="mix": one extra forward pass; summ=1: the compiled left-to-right scan)."""
        def f(model, x, sl):
            if getattr(model, "summ", 0):
                gm, thr, net = self.engine_args(model.V)
                return model.scan_gate(x, sl, gm, thr, net)[0]
            return self.pattern(model, x, sl)
        return f

    def engine_args(self, V):
        """(gate_mode, gate_thr, net tuple) for tiny_infer_gated.generate_gated."""
        import tiny_infer_gated as tg
        if self.kind == "top":
            return 0, self.thr, tg.NO_GATE_NET
        if self.kind in ("always", "never"):
            return (1 if self.kind == "always" else 2), 0.0, tg.NO_GATE_NET
        P = self.net
        return 3, self.thr, tg.gate_params(P["W1"], P["b1"], P["w2"], P["b2"], P["mu"], P["sd"], P.get("tokbias"), V)


@torch.no_grad()
def reference_teacher(model, seq, gate, tail=True):
    """PyTorch reference for the engine's teacher-forced mode: (prediction after every position of seq[:-1], gates)."""
    x = torch.from_numpy(np.asarray(seq[:-1], dtype=np.int64))[None]
    sl = model.shortlists(x)
    g, sc = gate.pattern(model, x, sl, True)
    _, D = model(x, torch.zeros_like(x), g if (model.kv == "mix" or model.summ) else None, diag=True, sl=sl)
    tok = D["exact_tok"] if tail else D["head_tok"]
    pred = torch.where(g[0], tok[0, :, 1], tok[0, :, 0]).numpy()
    return pred, g[0].numpy().astype(np.int64), sc[0]


@torch.no_grad()
def reference_generate(model, prompt, n_new, gate, tail=True):
    """PyTorch reference for exact greedy decoding of the gated model: the whole sequence is re-run for every new
    token. Returns (tokens, gate decision of every emitting position, smallest |score - threshold| seen)."""
    toks = [int(t) for t in prompt]
    gates, margin = [], np.inf
    for _ in range(n_new):
        x = torch.tensor([toks])
        sl = model.shortlists(x)
        g, sc = gate.pattern(model, x, sl, True)
        if gate.kind in ("top", "net"):
            pos_ = slice(None) if (model.kv == "mix" or model.summ) else slice(-1, None)     # earlier gates matter too
            margin = min(margin, float(np.abs(sc[0, pos_] - (-gate.thr if gate.kind == "top" else gate.thr)).min()))
        _, D = model(x, torch.zeros_like(x), g if (model.kv == "mix" or model.summ) else None, diag=True, sl=sl)
        k = 1 if bool(g[0, -1]) else 0
        toks.append(int((D["exact_tok"] if tail else D["head_tok"])[0, -1, k])); gates.append(k)
    return np.array(toks, dtype=np.int64), np.array(gates, dtype=np.int64), margin
