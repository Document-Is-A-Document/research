"""Laptop kit, optional last step: llama.cpp as the tuned baseline for SmolLM2-135M/360M on this machine (worker r2).

  python laptop/llama_baseline.py out=PATH machine=LABEL [models=135M,360M] [n_test=30] [threads=4] [gpu_layers=0,-1]
                                  [models_root=DIR] [refs_root=DIR]

Needs the `llama_cpp` module (llama-cpp-python; the laptop has no C compiler, so only a prebuilt wheel works). If it
cannot be imported the script writes a result that says so and exits 0: the step is skipped cleanly.
For each model: a GGUF file is looked for under models/gguf/SmolLM2-<size>-Instruct/ and otherwise downloaded from the
first of these Hugging Face repositories that exists: HuggingFaceTB/, bartowski/, unsloth/SmolLM2-<size>-Instruct-GGUF
(there is no HuggingFaceTB GGUF repository for the 135M model; checked 2026-12-22). The highest-precision file is
taken (f32 > f16 > q8_0 > ...); repository and file are recorded. The first n_test test prompts of results/exp03_gen_<model>.json.gz are decoded greedily (token ids fed
directly, <= 128 new tokens, repeat penalty off) with gpu_layers=0 (CPU) and, when the build supports it, with all
layers on the GPU. Reported: new tokens/s (wall-clock, prompt processing included, as in 03c's greedy run) and the
agreement of the outputs with the fp32 PyTorch reference (a quantised or fp16 file will not agree on every prompt).
"""
import glob, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kit  # noqa: E402

ROOT = kit.ROOT
opt = kit.parse_kv(sys.argv[1:])
out_path = os.path.join(ROOT, opt["out"])
models_root = opt.get("models_root", ROOT)
refs_root = opt.get("refs_root", ROOT)
R = {"machine": opt.get("machine", "unlabelled"), "date_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "runs": {}}
try:
    import llama_cpp
except Exception as e:
    R["skipped"] = f"llama_cpp is not importable ({e!r}); install a prebuilt llama-cpp-python wheel to run this baseline"
    kit.write_json_atomic(out_path, R)
    print("SKIPPED:", R["skipped"])
    sys.exit(0)
import numpy as np

R["llama_cpp_python"] = getattr(llama_cpp, "__version__", "?")
try:
    R["gpu_offload_supported"] = bool(llama_cpp.llama_supports_gpu_offload())
except Exception:
    R["gpu_offload_supported"] = None
threads = int(opt.get("threads", 4))
n_test = int(opt.get("n_test", 30))
PREF = ("f32", "fp32", "f16", "fp16", "q8_0", "q6_k", "q5_k_m", "q4_k_m")


def find_gguf(size):
    d = os.path.join(models_root, "models", "gguf", f"SmolLM2-{size}-Instruct")
    local = sorted(glob.glob(os.path.join(d, "*.gguf")))
    if not local:
        from huggingface_hub import hf_hub_download, list_repo_files
        rank = lambda f: next((i for i, p in enumerate(PREF) if p in f.lower()), len(PREF))
        found, errs = [], []
        for order, owner in enumerate(("HuggingFaceTB", "bartowski", "unsloth")):
            cand = f"{owner}/SmolLM2-{size}-Instruct-GGUF"
            try:
                found += [(rank(f), order, cand, f) for f in list_repo_files(cand) if f.lower().endswith(".gguf")]
            except Exception as e:
                errs.append(f"{owner}: {type(e).__name__}")
        assert found, f"no GGUF repository found for SmolLM2-{size}-Instruct ({'; '.join(errs)})"
        _, _, repo, best = sorted(found)[0]                         # highest precision first, then the order of the owners
        local = [hf_hub_download(repo, best, local_dir=d)]
        return local[0], f"https://huggingface.co/{repo} : {best}"
    rank = lambda f: next((i for i, p in enumerate(PREF) if p in os.path.basename(f).lower()), len(PREF))
    return sorted(local, key=rank)[0], "local file"


failed = False
for size in [s for s in opt.get("models", "135M,360M").split(",") if s]:
    name = f"SmolLM2-{size}-Instruct"
    try:
        G = kit.read_json(os.path.join(refs_root, "results", f"exp03_gen_{name}.json.gz"))
        assert G, f"results/exp03_gen_{name}.json.gz not found"
        tests, EOS, MAX_NEW = G["test"][:n_test], G["eos"], G["max_new"]
        path, src = find_gguf(size)
        row = {"gguf": os.path.basename(path), "gguf_source": src, "gguf_bytes": os.path.getsize(path), "n_test": len(tests), "threads": threads,
               "reference": f"results/exp03_gen_{name}.json.gz (fp32 PyTorch greedy outputs; generated on: {G.get('machine')})", "by_gpu_layers": {}}
        for ngl in [int(x) for x in opt.get("gpu_layers", "0,-1").split(",")]:
            if ngl != 0 and not R["gpu_offload_supported"]:
                row["by_gpu_layers"][str(ngl)] = {"skipped": "this llama_cpp build has no GPU offload"}
                continue
            llm = llama_cpp.Llama(model_path=path, n_ctx=2048, n_threads=threads, n_threads_batch=threads, n_gpu_layers=ngl, verbose=False)

            def gen(prompt):
                out = []
                for t in llm.generate(list(prompt), top_k=1, top_p=1.0, min_p=0.0, typical_p=1.0, temp=0.0, repeat_penalty=1.0, reset=True):
                    out.append(int(t))
                    if t == EOS or len(out) >= MAX_NEW:
                        break
                return out
            gen(tests[0]["prompt"])                                   # warm-up
            t0 = time.perf_counter(); outs = [gen(it["prompt"]) for it in tests]; wall = time.perf_counter() - t0
            ntok = sum(len(o) for o in outs)
            pref = [next((i for i, (a, b) in enumerate(zip(o, it["gen"])) if a != b), min(len(o), len(it["gen"]))) for o, it in zip(outs, tests)]
            row["by_gpu_layers"][str(ngl)] = {"new_tokens": ntok, "wall_seconds": wall, "tok_per_s": ntok / wall,
                                              "prompts_identical_to_fp32_reference": int(sum(o == it["gen"] for o, it in zip(outs, tests))),
                                              "mean_tokens_before_first_difference": float(np.mean(pref)),
                                              "mean_reference_length": float(np.mean([len(it["gen"]) for it in tests]))}
            print(name, "gpu_layers", ngl, row["by_gpu_layers"][str(ngl)], flush=True)
            del llm
        R["runs"][name] = row
    except Exception as e:
        failed = True
        R["runs"][name] = {"error": repr(e)}
        print(name, "FAILED:", repr(e), flush=True)
    kit.write_json_atomic(out_path, R)
kit.write_json_atomic(out_path, R)
sys.exit(1 if failed else 0)
