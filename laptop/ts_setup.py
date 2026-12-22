"""Laptop kit: the steps of experiments/setup_tinystories.sh that need more than "run a script", in plain Python
(the laptop has no bash). Worker r2.

  python laptop/ts_setup.py download out=PATH machine=LABEL [quick_mb=N] [source_root=DIR]
      data/tinystories/TinyStories-valid.txt and TinyStories-train.txt (the RAW files) from the Hugging Face dataset
      roneneldan/TinyStories (huggingface_hub first, plain urllib with resume as the fallback), unless the data is
      already there (raw, or de-duplicated with the originals kept as *.orig.txt). The sizes of the raw files are
      compared with the sizes all sessions of this project downloaded (1,924,281,556 and 19,447,282 bytes).
      quick_mb=N (smoke run): only the first N MiB of the train file (HTTP Range request, or a copy of the start of
      the raw train file under source_root when it is already there).
  python laptop/ts_setup.py dedup out=PATH machine=LABEL
      the de-duplication step of setup_tinystories.sh (since the audit of 2026-12-22: 30% of the validation stories
      are verbatim in the train file): if data/tinystories/.clean_v1 does not exist, token streams, tokenizer,
      evaluation set and indexes made from the raw files are deleted, experiments/06a0_tinystories_dedup.py is run
      (it replaces the two text files by the cleaned versions and keeps the originals as *.orig.txt) and the marker is
      written. Everything after this step reads clean data.
  python laptop/ts_setup.py index N_INDEX out=PATH machine=LABEL [min_free_gb=X]
      the order-4 successor index over the first N_INDEX tokens (implementations/tinystories_common.cached_index),
      with a memory check first: the build peaked at 8.6 GB for 2e8 tokens in the cloud (results/exp06_index_200000000.json).
      A damaged cache file from an interrupted build is removed and rebuilt.
The tokenisation itself is experiments/06a_tinystories_data.py, run by laptop/run_all.py as its own step.
"""
import os, shutil, sys, time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kit  # noqa: E402

ROOT = kit.ROOT
REPO = "roneneldan/TinyStories"
URL = "https://huggingface.co/datasets/" + REPO + "/resolve/main/{}"
D = os.path.join(ROOT, "data", "tinystories")
RAW_BYTES = {"TinyStories-train.txt": 1924281556, "TinyStories-valid.txt": 19447282}   # w7's run and r2's validation run
MARKER = os.path.join(D, ".clean_v1")


def peak_rss_gb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6          # Linux: kilobytes
    except ImportError:
        import psutil
        return psutil.Process().memory_info().peak_wset / 1e9                    # Windows: bytes


def http_fetch(url, dest, limit=None):
    """download url to dest through dest + '.part' with resume; limit: only the first `limit` bytes.
    Raises IOError when the connection ends before the whole file (or the first `limit` bytes) has arrived; the
    partial file is kept, so the next call continues from it."""
    part = dest + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if limit is not None and have >= limit:
        os.replace(part, dest)
        return
    rng = f"bytes={have}-" + (str(limit - 1) if limit is not None else "")
    req = urllib.request.Request(url, headers={"Range": rng, "User-Agent": "python-urllib"})
    try:
        r = urllib.request.urlopen(req, timeout=120)
    except urllib.error.HTTPError as e:
        if e.code == 416 and have:              # "range not satisfiable": the partial file already holds everything
            os.replace(part, dest)
            return
        raise
    with r:
        if r.status == 200 and have:                # the server ignored the Range header: start again
            have = 0
        total = None                                # size of the whole file, to recognise a connection that closed early
        cr = r.headers.get("Content-Range", "")
        if "/" in cr and cr.rsplit("/", 1)[1].isdigit():
            total = int(cr.rsplit("/", 1)[1])
        elif r.status == 200 and (r.headers.get("Content-Length") or "").isdigit():
            total = int(r.headers["Content-Length"])
        got = have
        with open(part, "ab" if have else "wb") as f:
            t0 = time.time()
            try:
                while True:
                    buf = r.read(1 << 22)
                    if not buf:
                        break
                    if limit is not None and got + len(buf) > limit:
                        buf = buf[:limit - got]
                    f.write(buf); got += len(buf)
                    if time.time() - t0 > 20:
                        print(f"  {os.path.basename(dest)}: {got / 1e6:.0f} MB", flush=True); t0 = time.time()
                    if limit is not None and got >= limit:
                        break
            except Exception as e:                  # e.g. http.client.IncompleteRead: what arrived stays in the .part file
                raise IOError(f"download interrupted after {got} bytes: {e!r}")
    want = total if limit is None else (min(limit, total) if total is not None else limit)
    if want is not None and got < want:             # the partial file stays, the next attempt resumes from it
        raise IOError(f"connection closed after {got} of {want} bytes")
    os.replace(part, dest)


def fetch(name, expected=None, limit=None):
    dest = os.path.join(D, name)
    want = limit if limit is not None else expected
    if os.path.exists(dest) and (want is None or os.path.getsize(dest) == want):
        return "already there"
    how, err = None, None
    if limit is None and not os.path.exists(dest + ".part"):
        try:
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(REPO, name, repo_type="dataset", local_dir=D)
            if os.path.abspath(p) != os.path.abspath(dest):
                shutil.copyfile(p, dest)
            how = "huggingface_hub"
        except Exception as e:                      # fall through to plain HTTP
            err = type(e).__name__
            print("huggingface_hub failed:", repr(e), "-> plain HTTP", flush=True)
    if how is None:
        last = None
        for attempt in range(8):
            try:
                http_fetch(URL.format(name), dest, limit)
                how = "urllib" + (f" (after huggingface_hub error {err})" if err else "")
                break
            except Exception as e:
                last = e
                print(f"  attempt {attempt + 1} failed: {e!r}; retrying (the partial file is kept)", flush=True)
                time.sleep(5 * (attempt + 1))
        if how is None:
            raise RuntimeError(f"could not download {name}: {last!r}")
    return how


def main(argv):
    mode = argv[0]
    opt = kit.parse_kv(argv[1:])
    out_path = os.path.join(ROOT, opt["out"])
    R = {"machine": opt.get("machine", "unlabelled"), "mode": mode, "date_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    if mode == "download":
        os.makedirs(D, exist_ok=True)
        limit = (int(opt["quick_mb"]) << 20) if "quick_mb" in opt else None
        t0 = time.time()
        R["files"] = {}
        for name in ("TinyStories-valid.txt", "TinyStories-train.txt"):
            orig = os.path.join(D, name[:-4] + ".orig.txt")
            if os.path.exists(orig) or (os.path.exists(MARKER) and os.path.exists(os.path.join(D, name))):
                R["files"][name] = {"how": "already there (de-duplicated data, originals kept)" if os.path.exists(orig) else "already there (clean)",
                                    "bytes": os.path.getsize(os.path.join(D, name)) if os.path.exists(os.path.join(D, name)) else None}
                print(name, R["files"][name], flush=True)
                continue
            lim = limit if name.endswith("train.txt") else None
            exp = None if lim is not None else RAW_BYTES[name]
            how = None
            src = opt.get("source_root")
            if lim is not None and src and not (os.path.exists(os.path.join(D, name)) and os.path.getsize(os.path.join(D, name)) == lim):
                # the smoke run takes the start of the RAW train file of the repository when that file is there
                sd = os.path.join(src, "data", "tinystories")
                raw = os.path.join(sd, name[:-4] + ".orig.txt")
                if not os.path.exists(raw) and not os.path.exists(os.path.join(sd, ".clean_v1")):
                    raw = os.path.join(sd, name)
                if os.path.exists(raw) and os.path.getsize(raw) >= lim:
                    with open(raw, "rb") as fa, open(os.path.join(D, name), "wb") as fb:
                        fb.write(fa.read(lim))
                    how = "first bytes copied from the raw file in the repository"
            how = how or fetch(name, exp, lim)
            size = os.path.getsize(os.path.join(D, name))
            R["files"][name] = {"bytes": size, "how": how, "expected_bytes": exp, "truncated_to_bytes": lim}
            print(name, R["files"][name], flush=True)
            if exp is not None and size != exp:
                R.setdefault("warnings", []).append(f"{name} has {size} bytes; every earlier download in this project had {exp}: the dataset "
                                                    "may have changed upstream; the next steps compare the data with the committed reference")
                print("WARNING:", R["warnings"][-1], flush=True)
        R["seconds"] = time.time() - t0
        R["source"] = "https://huggingface.co/datasets/" + REPO
        if limit is not None:
            R["quick_smoke_run_not_a_measurement"] = True
        kit.write_json_atomic(out_path, R)
    elif mode == "dedup":
        import glob, subprocess
        R["marker_existed"] = os.path.exists(MARKER)
        if not R["marker_existed"]:
            stale = (glob.glob(os.path.join(ROOT, "data", "tok", "ts_bpe8k_*.npy")) + glob.glob(os.path.join(ROOT, "data", "tok", "ts_gpt2c_*.npy"))
                     + [os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"), os.path.join(D, "eval_stories.json")]
                     + glob.glob(os.path.join(ROOT, "data", "idx", "*")))
            R["removed_files_made_from_raw_data"] = []
            for f in stale:
                if os.path.isfile(f):
                    kit.remove_retry(f)
                    R["removed_files_made_from_raw_data"].append(os.path.relpath(f, ROOT).replace(os.sep, "/"))
            t0 = time.time()
            r = subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "06a0_tinystories_dedup.py")], cwd=ROOT)
            if r.returncode != 0:
                sys.exit(f"ERROR: 06a0_tinystories_dedup.py ended with exit code {r.returncode}")
            R["dedup_seconds"] = time.time() - t0
            with open(MARKER, "w") as f:                 # setup_tinystories.sh tests only that the file exists
                f.write("clean v1: verbatim duplicates removed by experiments/06a0_tinystories_dedup.py\n")
        R["counts"] = kit.read_json(os.path.join(ROOT, "results", "exp06a0_tinystories_dedup.json"))
        R["file_bytes_after"] = {n: os.path.getsize(os.path.join(D, n)) for n in RAW_BYTES if os.path.exists(os.path.join(D, n))}
        print({k: v for k, v in R.items() if k != "counts"}, flush=True)
        kit.write_json_atomic(out_path, R)
    elif mode == "index":
        import numpy as np
        sys.path.insert(0, os.path.join(ROOT, "implementations"))
        import tinystories_common as tc
        N = int(float(argv[1]))
        inf = tc.info()
        need_gb = float(opt.get("min_free_gb", 1.0 + 9.0 * N / 2e8))
        cache = os.path.join(ROOT, "data", "idx", f"ts_bpe8k_succ4_{N}.npz")
        damaged = None
        if os.path.exists(cache):
            try:
                with np.load(cache) as z:
                    assert len(z.files) == 11
            except Exception as e:
                damaged = repr(e)
        if damaged:                         # removed here, not inside the except block: there the traceback still holds
            import gc                       # numpy's open file handle, and Windows cannot delete an open file
            gc.collect()
            print("removing damaged index cache", os.path.basename(cache), damaged, flush=True)
            os.remove(cache)
        try:
            import psutil
            avail = psutil.virtual_memory().available / 1e9
        except Exception:
            avail = None
        R.update(index_tokens=N, ram_available_gb_before=avail, ram_needed_gb_estimate=need_gb, cache_existed=os.path.exists(cache))
        if not os.path.exists(cache) and avail is not None and avail < need_gb:
            sys.exit(f"ERROR: the index build over {N:,} tokens needs about {need_gb:.1f} GB of free memory and only {avail:.1f} GB "
                     "is available. Close other applications and run again (this step only: --only ts_index).")
        t0 = time.time()
        IDX = tc.cached_index(N, inf["vocab"])
        R.update(index_bytes=int(sum(a.nbytes for a in IDX)), bytes_per_index_token=sum(a.nbytes for a in IDX) / N,
                 successor_entries_by_context_length_1_2_3=[int(len(IDX[1])), int(len(IDX[4])), int(len(IDX[7]))],
                 seconds=time.time() - t0, peak_rss_gb=peak_rss_gb())
        print(R, flush=True)
        kit.write_json_atomic(out_path, R)
    else:
        sys.exit("usage: ts_setup.py download|dedup|index ...")


if __name__ == "__main__":
    main(sys.argv[1:])
