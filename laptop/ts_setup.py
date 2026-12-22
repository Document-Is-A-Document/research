"""Laptop kit: the steps of experiments/setup_tinystories.sh that need more than "run a script", in plain Python
(the laptop has no bash). Worker r2.

  python laptop/ts_setup.py download out=PATH machine=LABEL [quick_mb=N] [source_root=DIR]
      data/tinystories/TinyStories-valid.txt and TinyStories-train.txt from the Hugging Face dataset
      roneneldan/TinyStories (huggingface_hub first, plain urllib with resume as the fallback). Sizes are checked
      against the committed reference results/exp06_tinystories_data.json when it is there.
      quick_mb=N (smoke run): only the first N MiB of the train file (HTTP Range request, or a copy of the start of
      source_root/data/tinystories/TinyStories-train.txt when the full file is already there).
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


def fetch(name, expected=None, limit=None, source_root=None):
    dest = os.path.join(D, name)
    want = limit if limit is not None else expected
    if os.path.exists(dest) and (want is None or os.path.getsize(dest) == want):
        return "already there"
    if limit is not None and source_root:
        src = os.path.join(source_root, "data", "tinystories", name)
        if os.path.exists(src) and os.path.getsize(src) >= limit:
            with open(src, "rb") as a, open(dest, "wb") as b:
                b.write(a.read(limit))
            return "first bytes copied from the full file in the repository"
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
        ref = kit.read_json(os.path.join(ROOT, "results", "exp06_tinystories_data.json")) or {}
        limit = (int(opt["quick_mb"]) << 20) if "quick_mb" in opt else None
        t0 = time.time()
        R["files"] = {}
        for name, key in (("TinyStories-valid.txt", "valid_file_bytes"), ("TinyStories-train.txt", "train_file_bytes")):
            lim = limit if name.endswith("train.txt") else None
            exp = None if lim is not None else ref.get(key)
            how = fetch(name, exp, lim, opt.get("source_root"))
            size = os.path.getsize(os.path.join(D, name))
            R["files"][name] = {"bytes": size, "how": how, "expected_bytes": exp, "truncated_to_bytes": lim}
            print(name, R["files"][name], flush=True)
            if exp is not None and size != exp:
                sys.exit(f"ERROR: {name} has {size} bytes, the reference run had {exp} (delete the file and run again; if the "
                         "dataset itself changed, the tokenised streams will differ from the cloud ones and the next step will say so)")
        R["seconds"] = time.time() - t0
        R["source"] = "https://huggingface.co/datasets/" + REPO
        if limit is not None:
            R["quick_smoke_run_not_a_measurement"] = True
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
        sys.exit("usage: ts_setup.py download|index ...")


if __name__ == "__main__":
    main(sys.argv[1:])
