"""Download the public models and datasets used by the experiments, and log what was fetched.

Sources (all public, no auth, no paid resources):
  HuggingFaceTB/SmolLM2-135M-Instruct, HuggingFaceTB/SmolLM2-360M-Instruct  (Apache-2.0 models)
  Salesforce/wikitext  (wikitext-103-raw-v1 parquet files)
  databricks/databricks-dolly-15k  (instruction prompts)
Out: models/, data/, results/downloads.json
"""
import json, os, time
from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS = [
    ("model", "HuggingFaceTB/SmolLM2-135M-Instruct", "models/SmolLM2-135M-Instruct", ["*.json", "*.safetensors", "*.txt"]),
    ("model", "HuggingFaceTB/SmolLM2-360M-Instruct", "models/SmolLM2-360M-Instruct", ["*.json", "*.safetensors", "*.txt"]),
    ("dataset", "Salesforce/wikitext", "data/wikitext", ["wikitext-103-raw-v1/*"]),
    ("dataset", "databricks/databricks-dolly-15k", "data/dolly", ["*.jsonl"]),
]
log = []
for kind, repo, dest, pats in JOBS:
    t0 = time.time()
    p = snapshot_download(repo_id=repo, repo_type=kind, local_dir=os.path.join(ROOT, dest), allow_patterns=pats)
    files = []
    for dp, _, fs in os.walk(p):
        if ".cache" in dp: continue
        for f in fs:
            fp = os.path.join(dp, f); files.append({"file": os.path.relpath(fp, ROOT), "bytes": os.path.getsize(fp)})
    log.append({"repo": repo, "type": kind, "url": f"https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{repo}",
                "seconds": round(time.time() - t0, 1), "total_bytes": sum(f["bytes"] for f in files), "files": files})
    print(repo, round(sum(f["bytes"] for f in files) / 1e6, 1), "MB")
json.dump(log, open(os.path.join(ROOT, "results", "downloads.json"), "w"), indent=1)
