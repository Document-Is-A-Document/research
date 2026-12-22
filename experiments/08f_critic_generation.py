"""EXP-08f: does text stay good when a large model only VETOES the samples of a small one?

A small "draft" model samples every token; a large "critic" model reads the same context and accepts the token x if
P_L(x) >= tau * max P_L (both at temperature T); otherwise the token is drawn from the critic's own distribution.
tau -> infinity is the critic alone, tau = 0 the draft model alone. In a draft-and-verify engine the accepted runs are
what a GPU critic certifies in one pass, so the acceptance rate sets the tokens per critic pass.
Quality is judged by a THIRD model that took no part in generation (TinyStories-33M): bits per byte it gives the
continuation (lower = more plausible; worker q9 found this measure to correlate at -0.84 to -0.88 with blind grades).

  python experiments/08f_critic_generation.py [T=0.7] [prompts=150] [new=150] [threads=4] [only="critic alone"]
Prompts: the first 20 GPT-2 tokens of clean evaluation stories of the strict subset (no near-duplicate in train).
Out: results/exp08f_critic_generation_T<T>.json, data/gap/08f_samples_T<T>.json (the generated texts).
Hardware-independent (token counts and likelihoods only).
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = dict(T=0.7, prompts=150, new=150, threads=4, critic="28M", judge="33M", only="")
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1); A[k] = type(A[k])(v)
torch.set_num_threads(int(A["threads"]))
T, NP, NEW, PLEN = float(A["T"]), int(A["prompts"]), int(A["new"]), 20
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
cache = os.path.join(ROOT, "models", "hf")
tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=cache)
load = lambda m: AutoModelForCausalLM.from_pretrained(f"roneneldan/TinyStories-{m}", cache_dir=cache).eval()
M = {m: load(m) for m in ("1M", "3M", A["critic"], A["judge"])}
EOS = tok.eos_token_id
stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
flags = json.load(open(os.path.join(ROOT, "data", "tinystories", "valid_clean_neardup_flags.json")))[:len(stories)]
prompts = []
for s, f in zip(stories, flags):
    ids = tok(s, add_special_tokens=False)["input_ids"]
    if f == 0 and len(ids) >= 120:
        prompts.append(ids[:PLEN])
    if len(prompts) == NP:
        break
P = torch.tensor(prompts)
B = len(prompts)


@torch.no_grad()
def generate(mode, draft=None, tau=0.0, seed=0, rule="ratio"):
    g = torch.Generator().manual_seed(seed)
    names = [n for n in ((draft,) if mode == "draft" else (A["critic"],) if mode == "critic_alone" else (draft, A["critic"]))]
    past = {n: None for n in names}; inp = P
    out = torch.full((B, NEW), EOS, dtype=torch.long); acc = torch.zeros((B, NEW), dtype=torch.bool)
    overlap = torch.zeros((B, NEW)); alive = torch.ones(B, dtype=torch.bool); length = torch.full((B,), NEW)
    for step in range(NEW):
        p = {}
        for n in names:
            o = M[n](input_ids=inp, past_key_values=past[n], use_cache=True)
            past[n] = o.past_key_values
            p[n] = torch.softmax(o.logits[:, -1].double() / T, -1)
        if mode == "draft":
            nxt = torch.multinomial(p[draft], 1, generator=g)[:, 0]
        elif mode == "critic_alone":
            nxt = torch.multinomial(p[A["critic"]], 1, generator=g)[:, 0]
        else:
            pS, pL = p[draft], p[A["critic"]]
            xs = torch.multinomial(pS, 1, generator=g)[:, 0]
            pLx = pL.gather(1, xs[:, None])[:, 0]
            if rule == "ratio":
                ok = pLx >= tau * pL.max(-1).values
            else:                                              # Medusa's typical acceptance, eps = 0.09, delta = 0.3
                H = -(pL * torch.log(pL.clamp_min(1e-30))).sum(-1)
                ok = pLx > torch.minimum(torch.tensor(0.09, dtype=torch.double), 0.3 * torch.exp(-H))
            xl = torch.multinomial(pL, 1, generator=g)[:, 0]
            nxt = torch.where(ok, xs, xl)
            acc[:, step] = ok
            overlap[:, step] = torch.minimum(pS, pL).sum(-1).float()   # acceptance of EXACT speculative sampling here
        out[:, step] = nxt
        ended = alive & (nxt == EOS)
        length[ended] = step                                    # tokens before the end marker
        alive = alive & ~ended
        inp = nxt[:, None]
        if not alive.any():
            break
    return out, acc, overlap, length


@torch.no_grad()
def judge(out, length, name):
    bits = np.zeros(B); nbytes = np.zeros(B)
    for a in range(0, B, 50):
        x = torch.cat([P[a:a + 50], out[a:a + 50]], 1)
        lp = torch.log_softmax(M[name](input_ids=x).logits.double(), -1)
        for r in range(x.shape[0]):
            n = int(length[a + r])
            if n == 0:
                continue
            tgt = x[r, PLEN:PLEN + n]
            bits[a + r] = float(-lp[r, PLEN - 1:PLEN + n - 1].gather(1, tgt[:, None]).sum() / math.log(2))
            nbytes[a + r] = len(tok.decode(tgt.tolist()).encode("utf-8"))
    return bits, nbytes


def runs(acc, length, k=16):
    passes = tokens = 0
    for r in range(B):
        ag = acc[r, :int(length[r])].numpy(); n = len(ag); t = 0
        while t < n:
            j = 0
            while j < k and t + j < n and ag[t + j]:
                j += 1
            tokens += min(j + 1, n - t); t += j + 1; passes += 1
    return tokens / max(passes, 1)


def distinct2(out, length):
    num = den = 0
    for r in range(B):
        w = tok.decode(out[r, :int(length[r])].tolist()).split()
        bg = list(zip(w, w[1:])); num += len(set(bg)); den += len(bg)
    return num / max(den, 1)


rng = np.random.default_rng(0)
R = {"T": T, "prompts": B, "prompt_tokens": PLEN, "new_tokens": NEW, "critic": A["critic"], "judge": A["judge"], "modes": {}}
S = {}
plan = [("critic alone (28M)", "critic_alone", None, 0.0, "ratio"), ("draft alone (1M)", "draft", "1M", 0.0, "ratio"),
        ("draft alone (3M)", "draft", "3M", 0.0, "ratio")]
for d in ("1M", "3M"):
    for tau in (0.3, 0.1, 0.03, 0.01):
        plan.append((f"{d} drafts, 28M vetoes, tau={tau}", "veto", d, tau, "ratio"))
    plan.append((f"{d} drafts, 28M vetoes, typical acceptance", "veto", d, 0.0, "typical"))
if A["only"]:                                          # e.g. only=critic  -> labels containing the word
    plan = [q for q in plan if A["only"] in q[0]]
SUF = ("_" + A["only"].replace(" ", "_")) if A["only"] else ""
t0 = time.time()
for label, mode, draft, tau, rule in plan:
    out, acc, ov, length = generate(mode, draft, tau, seed=1, rule=rule)
    row = {"mean_length_tokens": float(length.float().mean()), "ended_before_limit": float((length < NEW).float().mean()),
           "distinct_2": distinct2(out, length)}
    for jn in ((A["judge"],) if mode != "draft" else (A["judge"], A["critic"])):
        bits, nb = judge(out, length, jn)
        boot = [bits[i].sum() / nb[i].sum() for i in (rng.integers(0, B, B) for _ in range(1000))]
        row[f"bits_per_byte_by_{jn}"] = float(bits.sum() / nb.sum())
        row[f"bits_per_byte_by_{jn}_ci95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    if mode == "veto":
        m = torch.arange(NEW)[None, :] < length[:, None]
        row["acceptance"] = float(acc[m].float().mean())
        row["tokens_per_critic_pass_k16"] = runs(acc, length, 16); row["tokens_per_critic_pass_k8"] = runs(acc, length, 8)
        row["exact_speculative_sampling_acceptance_on_this_text"] = float(ov[m].mean())
    R["modes"][label] = row
    S[label] = [tok.decode(torch.cat([P[r], out[r, :int(length[r])]]).tolist()) for r in range(min(12, B))]
    print(label, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if not k.endswith("ci95")}, round(time.time() - t0), "s", flush=True)
    json.dump(R, open(os.path.join(ROOT, "results", f"exp08f_critic_generation_T{T}{SUF}.json"), "w"), indent=1)
json.dump(S, open(os.path.join(ROOT, "data", "gap", f"08f_samples_T{T}{SUF}.json"), "w"), indent=1)
