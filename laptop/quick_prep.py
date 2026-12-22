"""Laptop kit, --quick only: fill the sandbox root that the smoke run works in with small inputs (worker r2).

  python laptop/quick_prep.py source_root=REPOSITORY out=results/quick_prep.json machine=LABEL [train_rows=60000]

The smoke run executes copies of the scripts inside data/quick_root/, so nothing it writes can be mistaken for a
measurement or overwrite a real file. This step writes there: the first train_rows rows of the WikiText-103 train
parquet (test and validation whole), and copies of the EXP-03 reference outputs and of the published models' quality files (clean evaluation).
"""
import glob, os, shutil, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kit  # noqa: E402

ROOT = kit.ROOT
opt = kit.parse_kv(sys.argv[1:])
SRC = opt["source_root"]
assert os.path.abspath(SRC) != os.path.abspath(ROOT), "quick_prep.py is meant to run inside the sandbox copy"
rows = int(opt.get("train_rows", 60000))
R = {"machine": opt.get("machine", "unlabelled"), "source_root": SRC, "train_rows": rows, "quick_smoke_run_not_a_measurement": True, "copied": []}
t0 = time.time()
import pyarrow as pa
import pyarrow.parquet as pq

wsrc = os.path.join(SRC, "data", "wikitext", "wikitext-103-raw-v1")
wdst = os.path.join(ROOT, "data", "wikitext", "wikitext-103-raw-v1")
os.makedirs(wdst, exist_ok=True)
for old in glob.glob(os.path.join(wdst, "*.parquet")):
    os.remove(old)
for split in ("test", "validation"):
    for f in sorted(glob.glob(os.path.join(wsrc, f"{split}-*.parquet"))):
        shutil.copyfile(f, os.path.join(wdst, os.path.basename(f)))
train = sorted(glob.glob(os.path.join(wsrc, "train-*.parquet")))
assert train, f"no WikiText-103 parquet files under {wsrc}: run experiments/00_download_assets.py first"
text = []
for batch in pq.ParquetFile(train[0]).iter_batches(batch_size=20000, columns=["text"]):
    text += batch.column(0).to_pylist()
    if len(text) >= rows:
        break
text = text[:rows]
pq.write_table(pa.table({"text": text}), os.path.join(wdst, "train-00000-of-00001.parquet"))
R["wikitext_train_rows_written"] = len(text)
R["wikitext_train_bytes"] = sum(len(t.encode("utf-8")) for t in text)
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
for pat in ("exp03_gen_*.json.gz", "exp06clean_dense_*.json"):
    for f in sorted(glob.glob(os.path.join(SRC, "results", pat))):
        shutil.copyfile(f, os.path.join(ROOT, "results", os.path.basename(f)))
        R["copied"].append("results/" + os.path.basename(f))
R["seconds"] = time.time() - t0
kit.write_json_atomic(os.path.join(ROOT, opt["out"]), R)
print(R)
