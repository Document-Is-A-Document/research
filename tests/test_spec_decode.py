"""The speculative-decoding loop (implementations/spec_decode.py) and the transformers compatibility helpers
(implementations/hf_compat.py), on a randomly initialised tiny Llama model: no download, runs on any transformers
version that has LlamaForCausalLM. Worker r2.

  - plain greedy with the KV cache equals greedy without a cache (full forward pass per token);
  - the speculative loop is lossless for every draft length and actually accepts drafts;
  - crop_cache: a cropped cache gives the same logits as a fresh pass (whatever cache class this version returns),
    and the legacy tuple format is cropped correctly;
  - load_causal_lm returns the requested dtype whichever keyword this transformers version wants;
  - the scripts 03a (test_only=1) and 03c (ks=..., out=..., device=cpu) run end to end on the tiny model.
"""
import gzip, json, os, subprocess, sys
import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
transformers = pytest.importorskip("transformers")
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402
import hf_compat  # noqa: E402
import spec_decode  # noqa: E402
from suffix_store import SuffixStore  # noqa: E402

V, EOS, SEP, MAX_NEW, MAX_N = 48, 2, 48 + 7, 40, 16


def tiny(dtype=torch.float64, seed=0):
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256, bos_token_id=1, eos_token_id=EOS, pad_token_id=EOS)
    return LlamaForCausalLM(cfg).to(dtype).eval()


@torch.no_grad()
def greedy_no_cache(model, prompt, max_new=MAX_NEW):
    full, gen = list(prompt), []
    while len(gen) < max_new and (not gen or gen[-1] != EOS):
        t = int(model(torch.tensor([full])).logits[0, -1].argmax())
        full.append(t); gen.append(t)
    return gen


@pytest.fixture(scope="module")
def setup():
    model = tiny()
    rng = np.random.default_rng(0)
    prompts = [[1] + [int(x) for x in rng.integers(3, V, size=int(rng.integers(4, 12)))] for _ in range(14)]
    refs = [greedy_no_cache(model, p) for p in prompts]
    seq = []
    for p, g in zip(prompts[6:], refs[6:]):                 # store = outputs of other prompts
        seq += p[-16:] + g + [SEP]
    store = SuffixStore(np.asarray(seq, dtype=np.int64), SEP, max_n=MAX_N)
    return model, prompts[:6], refs[:6], store


def test_greedy_with_cache_equals_greedy_without(setup):
    model, prompts, refs, store = setup
    for p, r in zip(prompts, refs):
        g, passes, drafted, _, _ = spec_decode.decode(model, p, 0, store=store, eos=EOS, max_new=MAX_NEW, max_n=MAX_N)
        assert g == r and passes == len(r) and drafted == 0


@pytest.mark.parametrize("k", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("use_store", [True, False])
def test_speculative_loop_is_lossless(setup, k, use_store):
    model, prompts, refs, store = setup
    tokens = passes = 0
    for p, r in zip(prompts, refs):
        g, ps, drafted, _, _ = spec_decode.decode(model, p, k, store=store, use_store=use_store, eos=EOS, max_new=MAX_NEW, max_n=MAX_N)
        assert g == r
        tokens += len(g); passes += ps
    assert passes <= tokens
    if k >= 4:
        assert passes < tokens, "no draft token was ever accepted: the test does not exercise the accept/crop path"


def test_crop_cache_matches_fresh_pass():
    model = tiny()
    a, b, c = [1, 5, 9, 11, 7, 30, 21, 8, 4, 17], [3, 3, 12, 40, 6], [22, 13, 9]
    with torch.no_grad():
        o1 = model(torch.tensor([a]), use_cache=True)
        o2 = model(torch.tensor([b]), past_key_values=o1.past_key_values, use_cache=True)
        assert hf_compat.cache_len(o2.past_key_values) == len(a) + len(b)
        cache = hf_compat.crop_cache(o2.past_key_values, len(b))
        assert hf_compat.cache_len(cache) == len(a)
        o3 = model(torch.tensor([c]), past_key_values=cache, use_cache=True)
        fresh = model(torch.tensor([a + c])).logits[0, len(a):]
    assert torch.allclose(o3.logits[0], fresh, atol=1e-9, rtol=0)
    assert hf_compat.crop_cache(cache, 0) is cache and hf_compat.crop_cache(None, 3) is None


def test_crop_cache_legacy_tuple_format():
    legacy = tuple((torch.arange(2 * 3 * 7 * 4.0).reshape(1, 6, 7, 4), torch.arange(2 * 3 * 7 * 4.0).reshape(1, 6, 7, 4) + 1) for _ in range(3))
    out = hf_compat.crop_cache(legacy, 2)
    assert hf_compat.cache_len(legacy) == 7 and hf_compat.cache_len(out) == 5 and len(out) == 3
    for (k0, v0), (k1, v1) in zip(legacy, out):
        assert torch.equal(k1, k0[:, :, :5]) and torch.equal(v1, v0[:, :, :5])
    assert hf_compat.cache_len(legacy) == 7                 # the original tuple is untouched


def test_measure_alpha_runs_and_keeps_cache_length():
    model = tiny()
    secs, alpha = spec_decode.measure_alpha(model, [1, 5, 9, 11, 7, 30, 21, 8], ks=(0, 1, 4), reps=2)
    assert set(secs) == {"0", "1", "4"} and set(alpha) == {"1", "4"} and all(v > 0 for v in secs.values())


def test_load_causal_lm_dtype(tmp_path):
    tiny(torch.float32).half().save_pretrained(str(tmp_path / "m"))        # stored as fp16, like the SmolLM2 files' bf16
    m = hf_compat.load_causal_lm(str(tmp_path / "m"), torch.float32)
    assert next(m.parameters()).dtype == torch.float32 and not m.training
    assert set(hf_compat.versions()) == {"torch", "transformers"}


def test_scripts_03a_test_only_and_03c_options(tmp_path):
    """end to end on a tiny model directory: 03a test_only=1 keeps the store and never overwrites the reference;
    03c with ks=, out=, device=cpu reproduces greedy for every k and labels the result with the label it was given."""
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    mdir = tmp_path / "TinyLlama-test"
    model = tiny(torch.float32)
    model.save_pretrained(str(mdir))
    tk = Tokenizer(models.WordLevel({f"t{i}": i for i in range(V)}, unk_token="t0"))
    PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="t1", eos_token=f"t{EOS}", pad_token=f"t{EOS}").save_pretrained(str(mdir))
    rng = np.random.default_rng(1)
    mk = lambda: [1] + [int(x) for x in rng.integers(3, V, size=int(rng.integers(4, 12)))]
    item = lambda p, g: {"row": 0, "category": "x", "prompt": p, "gen": g, "human": [5, EOS]}
    tests = [mk() for _ in range(4)]
    stores = [mk() for _ in range(6)]
    ref = {"model": "TinyLlama-test", "machine": "SOME OTHER MACHINE (reference)", "device": "cpu", "eos": EOS, "vocab": V, "max_new": 128,
           "test": [item(p, [7, 7, EOS]) for p in tests],                       # deliberately wrong reference outputs
           "store": [item(p, greedy_no_cache(model, p, 128)) for p in stores]}
    ref_path, regen_path, out_path = tmp_path / "ref.json.gz", tmp_path / "regen.json.gz", tmp_path / "loop.json"
    with gzip.open(ref_path, "wt", encoding="utf-8") as f:
        json.dump(ref, f)
    before = ref_path.read_bytes()
    env = dict(os.environ, OMP_NUM_THREADS="1")
    run = lambda *a: subprocess.run([sys.executable, *a], cwd=ROOT, env=env, capture_output=True, text=True)
    r = run(os.path.join(ROOT, "experiments", "03a_generate.py"), str(mdir), "0", "3", "1", "LABEL-A", "test_only=1",
            f"ref={ref_path}", f"out={regen_path}", "device=cpu")
    assert r.returncode == 0, r.stdout + r.stderr
    assert ref_path.read_bytes() == before
    with gzip.open(regen_path, "rt") as f:                    # closed explicitly: Windows cannot delete an open file
        G = json.load(f)
    assert G["machine"] == "LABEL-A" and G["test_generated_on"] == "LABEL-A" and G["store_generated_on"] == "SOME OTHER MACHINE (reference)"
    assert len(G["test"]) == 3 and G["store"] == ref["store"] and G["test_prompts_differing_from_reference_file"] == 3
    assert [t["prompt"] for t in G["test"]] == tests[:3]
    r = run(os.path.join(ROOT, "experiments", "03c_speculative_loop.py"), str(mdir), "3", "16", "LABEL-B", "ks=2,8",
            f"ref={regen_path}", f"out={out_path}", "device=cpu", "threads=1", "warmup=1", "greedy_again=1", "alpha_reps=2")
    assert r.returncode == 0, r.stdout + r.stderr
    with open(out_path) as f:
        R = json.load(f)
    assert R["machine"] == "LABEL-B" and R["device"] == "cpu" and R["ks"] == [2, 8] and set(R["by_k"]) == {"2", "8"}
    assert R["reference_generated_on"] == {"test": "LABEL-A", "store": "SOME OTHER MACHINE (reference)"}
    assert R["configs"]["greedy"]["prompts_differing_from_reference"] == 0
    for k in ("2", "8"):
        for c in ("self+context", "context"):
            assert R["by_k"][k][c]["prompts_differing_from_reference"] == 0
            assert R["by_k"][k][c]["prompts_differing_from_same_run_greedy"] == 0
            assert R["by_k"][k][c]["tokens"] == R["configs"]["greedy"]["tokens"]
    assert "greedy_repeat_at_end" in R["configs"] and set(R["alpha_by_k"]) == {"1", "2", "4", "8", "16", "32", "64"}
