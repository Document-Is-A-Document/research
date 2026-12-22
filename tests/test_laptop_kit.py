"""The laptop kit's runner (laptop/run_all.py, worker r2) with small fake steps in a temporary directory: skipping of
finished steps, continuing after a failure, resuming after an interruption, the fallback, protection of committed
reference files, the machine-label guard, staleness of downstream steps, --dry-run; and properties of the real step
list (every result path carries the machine tag, no existing result file is an output, every command gets the label).
"""
import json, os, sys
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "laptop"))
import kit  # noqa: E402
import run_all  # noqa: E402

LAPTOP = {"cpu": "Intel(R) Core(TM) i5-10300H CPU @ 2.50GHz", "processor": "Intel64 Family 6 Model 165 Stepping 2, GenuineIntel",
          "cores_logical": 8, "cores_physical": 4, "os": "Windows", "torch": "2.6.0+cu124", "cuda_available": True,
          "gpu": "NVIDIA GeForce GTX 1650 Ti", "nvidia_smi": False, "llama_cpp": None}
CLOUD = {"cpu": "Intel(R) Xeon(R) Processor @ 2.30GHz", "processor": "x86_64", "cores_logical": 4, "cores_physical": 4, "os": "Linux",
         "torch": "2.16.0", "cuda_available": False, "gpu": None, "nvidia_smi": False, "llama_cpp": None}
WRITE = ("import json, sys\n"
         "path, label, extra = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}\n"
         "print('hello from the step')\n"
         "d = {'machine': label, 'value': 1}; d.update(extra)\n"
         "json.dump(d, open(path, 'w'))\n")


def make(tmp_path, monkeypatch, steps_fn, argv=(), facts=CLOUD):
    monkeypatch.setattr(run_all, "REAL_ROOT", str(tmp_path))
    monkeypatch.setattr(kit, "machine_facts", lambda python=None: dict(facts))
    monkeypatch.setattr(run_all, "build_steps", steps_fn)
    os.makedirs(tmp_path / "results", exist_ok=True)
    return run_all.Runner(run_all.parse_args(list(argv) + ["--quiet"]))


def jload(p):
    with open(p) as f:
        return json.load(f)


def jdump(obj, p):
    with open(p, "w") as f:
        json.dump(obj, f)


def text(p):
    with open(p) as f:
        return f.read()


def writer(c, out, label=None, extra=None):
    return [c.py, "-c", WRITE, out, c.label if label is None else label] + ([json.dumps(extra)] if extra else [])


def status(tmp_path, tag="nontarget"):
    with open(tmp_path / "results" / f"{tag}_run_manifest.json") as f:
        m = json.load(f)
    return {k: v["status"] for k, v in m["steps"].items()}, m


def test_npy_and_json_completeness(tmp_path):
    a = np.arange(1000, dtype=np.uint16)
    np.save(tmp_path / "a.npy", a)
    assert run_all.npy_complete(str(tmp_path / "a.npy"))
    (tmp_path / "short.npy").write_bytes((tmp_path / "a.npy").read_bytes()[:-10])
    (tmp_path / "junk.npy").write_bytes(b"not an array")
    assert not run_all.npy_complete(str(tmp_path / "short.npy")) and not run_all.npy_complete(str(tmp_path / "junk.npy"))
    np.savez(tmp_path / "z.npz", a=a)
    assert run_all.output_complete(str(tmp_path / "z.npz"))[0]
    (tmp_path / "cut.npz").write_bytes((tmp_path / "z.npz").read_bytes()[:200])
    assert not run_all.output_complete(str(tmp_path / "cut.npz"))[0]
    (tmp_path / "r.json").write_text(json.dumps({"curve": []}))
    assert run_all.output_complete(str(tmp_path / "r.json"))[0]
    assert not run_all.output_complete(str(tmp_path / "r.json"), "test")[0]           # a training run that has not finished
    (tmp_path / "half.json").write_text('{"curve": [1, 2')
    assert not run_all.output_complete(str(tmp_path / "half.json"))[0]
    assert not run_all.output_complete(str(tmp_path / "missing.json"))[0]


def test_target_detection_and_label():
    assert kit.is_target(LAPTOP) and not kit.is_target(CLOUD)
    assert kit.is_target(dict(LAPTOP, cpu="unknown CPU"))                             # recognised by processor string + GPU
    assert not kit.is_target(dict(LAPTOP, cpu="unknown CPU", gpu="NVIDIA GeForce RTX 3060"))
    assert kit.base_label(LAPTOP).startswith(kit.TARGET_PREFIX) and "i5-10300H" in kit.base_label(LAPTOP)
    assert kit.base_label(CLOUD).startswith(kit.OTHER_PREFIX)
    assert "QUICK SMOKE RUN" in kit.base_label(CLOUD, quick=True)
    assert not kit.TARGET_PREFIX.startswith(kit.OTHER_PREFIX) and not kit.OTHER_PREFIX.startswith(kit.TARGET_PREFIX)


def test_run_skip_fail_continue_and_resume(tmp_path, monkeypatch):
    def steps(c):
        S = run_all.Step
        return [S("a", "ok step", writer(c, "results/nontarget_a.json"), [("results/nontarget_a.json", "value")], 0.1),
                S("b", "failing step", [c.py, "-c", "import sys; print('about to fail'); sys.exit(3)"], ["results/nontarget_b.json"], 0.1),
                S("c", "needs b", writer(c, "results/nontarget_c.json"), ["results/nontarget_c.json"], 0.1, requires=["b"]),
                S("g", "gpu only", writer(c, "results/nontarget_g.json"), ["results/nontarget_g.json"], 0.1, gpu="required", device="cuda"),
                S("d", "ok after a failure", writer(c, "results/nontarget_d.json"), ["results/nontarget_d.json"], 0.1)]
    r = make(tmp_path, monkeypatch, steps)
    assert r.main() == 1                                                              # a step failed, the run went on
    st, m = status(tmp_path)
    assert st == {"a": "done", "b": "failed", "c": "skipped", "g": "skipped", "d": "done"}
    assert m["steps"]["b"]["exit_code"] == 3 and m["steps"]["a"]["exit_code"] == 0
    assert "CUDA" in m["steps"]["g"]["note"] and "needs step b" in m["steps"]["c"]["note"]
    assert m["machine"]["cpu"] == CLOUD["cpu"] and m["machine_label"].startswith(kit.OTHER_PREFIX) and m["is_target_laptop"] is False
    for k in ("started_utc", "ended_utc", "seconds", "command", "log"):
        assert k in m["steps"]["a"]
    assert "hello from the step" in text(tmp_path / m["steps"]["a"]["log"])
    assert "about to fail" in text(tmp_path / "logs" / "nontarget_b.log")
    assert not os.path.exists(tmp_path / "logs" / "nontarget_run_all.lock")
    # second run: finished steps are skipped, the failed one is tried again
    r = make(tmp_path, monkeypatch, steps)
    assert r.main() == 1
    rows = {x[0]: x[1] for x in r.rows}
    assert rows["a"] == "already done" and rows["d"] == "already done" and rows["b"] == "failed"
    _, m = status(tmp_path)
    assert m["steps"]["a"]["attempts"] == 1 and m["steps"]["b"]["attempts"] == 2 and len(m["runs"]) == 2
    # --force runs a finished step again
    r = make(tmp_path, monkeypatch, steps, ["--only", "a", "--force"])
    assert r.main() == 0
    assert status(tmp_path)[1]["steps"]["a"]["attempts"] == 2


def test_label_guard_rejects_a_result_with_another_machines_label(tmp_path, monkeypatch):
    def steps(c):
        return [run_all.Step("a", "writes a cloud label", writer(c, "results/nontarget_a.json", "cloud CPU child container"),
                             ["results/nontarget_a.json"], 0.1)]
    r = make(tmp_path, monkeypatch, steps)
    assert r.main() == 1
    st, m = status(tmp_path)
    assert st["a"] == "failed" and "LABEL PROBLEM" in m["steps"]["a"]["note"]
    # ... and a file that is already there with another label is not accepted as this machine's result
    def steps2(c):
        return [run_all.Step("a", "ok", writer(c, "results/nontarget_a.json"), ["results/nontarget_a.json"], 0.1)]
    os.remove(tmp_path / "results" / "nontarget_run_manifest.json")
    r = make(tmp_path, monkeypatch, steps2)
    act, why = r.decide(r.steps[0])
    assert act == "run" and "label" in why


def test_fallback_when_the_first_command_fails(tmp_path, monkeypatch):
    def steps(c):
        return [run_all.Step("t", "gpu first", [c.py, "-c", "raise SystemExit('CUDA out of memory')"], ["results/nontarget_t.json"], 0.1,
                             gpu="preferred", device="cuda",
                             fallback={"cmd": writer(c, "results/nontarget_t.json"), "device": "cpu", "note": "the GPU run failed: CPU"})]
    r = make(tmp_path, monkeypatch, steps, facts=dict(CLOUD, cuda_available=True))
    assert r.main() == 0
    st, m = status(tmp_path)
    rec = m["steps"]["t"]
    assert st["t"] == "done" and rec["device"] == "cpu" and "GPU run failed" in rec["fallback_used"] and rec["first_attempt"]["exit_code"] == 1


def test_committed_reference_files_are_restored(tmp_path, monkeypatch):
    os.makedirs(tmp_path / "results", exist_ok=True)
    ref = tmp_path / "results" / "ref.json"
    ref.write_text(json.dumps({"vocab": 8192, "seconds": 1.0}))
    before = ref.read_bytes()
    overwrite = "import json, sys; json.dump({'vocab': int(sys.argv[1]), 'seconds': 99.0}, open('results/ref.json', 'w'))"

    def steps_same(c):
        return [run_all.Step("tok", "rewrites the reference", [c.py, "-c", overwrite, "8192"], ["results/nontarget_ref.json"], 0.1, protect=["results/ref.json"])]

    def steps_diff(c):
        return [run_all.Step("tok", "rewrites the reference", [c.py, "-c", overwrite, "8000"], ["results/nontarget_ref.json"], 0.1, protect=["results/ref.json"])]
    r = make(tmp_path, monkeypatch, steps_same)
    assert r.main() == 0 and ref.read_bytes() == before
    mine = jload(tmp_path / "results" / "nontarget_ref.json")
    assert mine["identical_to_committed_reference"] is True and mine["machine"].startswith(kit.OTHER_PREFIX) and mine["seconds"] == 99.0
    r = make(tmp_path, monkeypatch, steps_diff, ["--force"])
    assert r.main() == 0 and ref.read_bytes() == before
    mine = jload(tmp_path / "results" / "nontarget_ref.json")
    assert mine["identical_to_committed_reference"] is False and mine["vocab"] == 8000
    assert "DIFFERS" in status(tmp_path)[1]["steps"]["tok"]["note"]
    # a backup left behind by a killed run is put back at the next start
    os.makedirs(r.protect_dir, exist_ok=True)
    (tmp_path / "logs" / "nontarget_protect" / "ref.json").write_bytes(before)
    ref.write_text("{\"vocab\": 1}")
    r = make(tmp_path, monkeypatch, steps_same)
    r.main()
    assert ref.read_bytes() == before


def test_interrupted_step_is_rerun_and_stale_downstream_too(tmp_path, monkeypatch):
    def steps(c):
        S = run_all.Step
        return [S("a", "first", writer(c, "results/nontarget_a.json", extra={"fresh": True}), [("results/nontarget_a.json", "value")], 0.1),
                S("b", "second", writer(c, "results/nontarget_b.json"), ["results/nontarget_b.json"], 0.1, requires=["a"])]
    r = make(tmp_path, monkeypatch, steps)
    assert r.main() == 0
    # simulate a runner that died while step a was running and left a complete-looking but old output behind
    mp = tmp_path / "results" / "nontarget_run_manifest.json"
    m = jload(mp)
    m["steps"]["a"].update(status="running", pid=2 ** 22 + 12345)
    jdump(m, mp)
    (tmp_path / "results" / "nontarget_a.json").write_text(json.dumps({"machine": m["machine_label"], "value": 0, "fresh": False}))
    r = make(tmp_path, monkeypatch, steps)
    assert r.decide(r.by_name["a"])[0] == "run"
    assert r.main() == 0
    assert jload(tmp_path / "results" / "nontarget_a.json")["fresh"] is True
    rows = {x[0]: x for x in r.rows}
    assert rows["a"][1] == "done" and rows["b"][1] == "done"                          # b ran again: its input step ran again
    _, m = status(tmp_path)
    assert m["steps"]["a"]["attempts"] == 2 and m["steps"]["b"]["attempts"] == 2 and "ran again" in m["steps"]["b"]["run_because"]
    r = make(tmp_path, monkeypatch, steps)
    assert r.main() == 0 and {x[1] for x in r.rows} == {"already done"}


def test_dry_run_and_list_write_nothing(tmp_path, monkeypatch, capsys):
    def steps(c):
        return [run_all.Step("a", "ok step", writer(c, "results/nontarget_a.json"), ["results/nontarget_a.json"], 0.1),
                run_all.Step("b", "after a", writer(c, "results/nontarget_b.json"), ["results/nontarget_b.json"], 0.1, requires=["a"])]
    for flag in ("--dry-run", "--list"):
        r = make(tmp_path, monkeypatch, steps, [flag])
        assert r.main() == 0
        assert os.listdir(tmp_path / "results") == [] and not os.path.exists(tmp_path / "logs")
    out = capsys.readouterr().out
    assert "WOULD RUN" in out and "after a" in out and "command:" in out
    with pytest.raises(SystemExit):
        make(tmp_path, monkeypatch, steps, ["--only", "nosuchstep"]).main()


@pytest.mark.parametrize("facts,quick", [(LAPTOP, False), (LAPTOP, True), (CLOUD, False), (CLOUD, True)])
def test_real_step_list(facts, quick, monkeypatch, tmp_path):
    monkeypatch.setattr(kit, "machine_facts", lambda python=None: dict(facts))
    monkeypatch.setattr(run_all, "REAL_ROOT", str(tmp_path))       # an empty root: the test must not depend on earlier kit outputs
    r = run_all.Runner(run_all.parse_args(["--quick"] if quick else []))
    c, steps = r.c, r.steps
    tag = "laptop" if facts is LAPTOP else "nontarget"
    assert c.tag == tag and c.label.startswith(kit.TARGET_PREFIX if facts is LAPTOP else kit.OTHER_PREFIX)
    assert ("QUICK SMOKE RUN" in c.label) == quick
    names = [s.name for s in steps]
    assert len(names) == len(set(names))
    key_steps = ["env_check", "spec_gpu_135M", "spec_cpu_135M", "wt_tokenize", "wt_train", "wt_timing", "ts_download", "ts_dedup", "ts_tokenize",
                 "ts_index", "ts_train", "ts_train_full", "ts_timing", "ts_timing_p0", "hw_calibration", "wt_full_train", "wt_like_for_like",
                 "llama_cpp", "summary"]
    assert [n for n in names if n in key_steps] == key_steps
    data_steps = {"wt_tokenize", "ts_tokenize", "ts_evalsets"}  # they rewrite a committed JSON, which the runner protects
    for s in steps:
        for req in s.requires:
            assert req in names and names.index(req) < names.index(s.name)
        for out, _ in s.outputs:
            assert not os.path.isabs(out)
            if out.startswith("results/"):
                # the tag in the name is what keeps a run from ever writing over a committed cloud result
                # (none of those has "laptop_" or "nontarget_" in its name)
                assert tag + "_" in out, f"{s.name}: result path {out} does not carry the machine tag"
        if s.name in data_steps:
            assert s.protect, s.name
        else:
            # the label is passed to the script, or the script copies it from an earlier result of the kit (p0's scoring)
            assert any(c.label in arg for arg in s.cmd) or (s.label_from and tag + "_" in s.label_from), f"{s.name}: no machine label"
            if s.fallback:
                assert any(c.label in arg for arg in s.fallback["cmd"])
        if s.device == "cuda":
            assert s.gpu in ("required", "preferred") and any(a == "device=cuda" for a in s.cmd)
            if not c.cuda:                                     # without CUDA a GPU command must never be started
                assert s.gpu == "required" and r.decide(s)[0] == "skip"
        elif s.name.startswith(("spec_cpu", "wt_train", "ts_train")):
            assert any(a == "device=cpu" for a in s.cmd)
        script = os.path.join(ROOT, s.cmd[1])
        assert os.path.exists(script), script
    by = {s.name: s for s in steps}
    if facts is LAPTOP:
        assert by["wt_train"].fallback and "tokens=5e6" in by["wt_train"].fallback["cmd"] or quick
        assert r.decide(by["spec_gpu_135M"])[0] == "run"
    else:
        act, why = r.decide(by["spec_gpu_135M"])
        assert act == "skip" and "CUDA" in why
    assert all(by[n].threads == 1 for n in ("wt_timing", "ts_timing", "ts_timing_p0", "wt_like_for_like", "wt_full_timing"))
    # the audited protocols: clean TinyStories (de-duplication before tokenising), duplicate prompts out of the store,
    # a1's harness with a note that is not the cloud's
    assert "ts_dedup" in by["ts_tokenize"].requires and by["ts_dedup"].protect
    assert all("dedup_prompts=1" in by[n].cmd for n in names if n.startswith(("spec_gpu", "spec_cpu")))
    assert any(a.startswith("note=") and "cloud" not in a for a in by["wt_like_for_like"].cmd)
    assert "clean" in by["ts_train"].cmd[2] and "full=1" in by["ts_train_full"].cmd
    assert ("quick_prep" in by) == quick
    # no result file written by the cloud sessions is named like a kit output
    import subprocess
    try:
        tracked = subprocess.run(["git", "-C", ROOT, "ls-files", "results"], capture_output=True, text=True).stdout.split()
    except OSError:                                                # git is not on the PATH (e.g. only a desktop client)
        tracked = []
    kit_made = ("laptop_", "nontarget_")
    outs = {o for s in steps for o, _ in s.outputs}
    assert not [t for t in tracked if t in outs and not any(k in t for k in kit_made)]


def test_max_minutes_stops_before_a_step_that_would_not_fit(tmp_path, monkeypatch):
    def steps(c):
        return [run_all.Step("a", "short", writer(c, "results/nontarget_a.json"), ["results/nontarget_a.json"], 1),
                run_all.Step("b", "long", writer(c, "results/nontarget_b.json"), ["results/nontarget_b.json"], 500)]
    r = make(tmp_path, monkeypatch, steps, ["--max-minutes", "60"])
    assert r.main() == 0
    st, m = status(tmp_path)
    assert st == {"a": "done", "b": "skipped"} and "--max-minutes" in m["steps"]["b"]["note"]


def test_reference_is_regenerated_only_when_the_gpu_differs_from_the_cloud(tmp_path, monkeypatch):
    """the conditional steps of EXP-03c: 03a test_only and the re-run happen only if plain greedy on the GPU differs
    from the cloud reference on some prompt (real step list, laptop facts, a made-up GPU result file)."""
    monkeypatch.setattr(run_all, "REAL_ROOT", str(tmp_path))
    monkeypatch.setattr(kit, "machine_facts", lambda python=None: dict(LAPTOP))
    os.makedirs(tmp_path / "results")
    r = run_all.Runner(run_all.parse_args([]))
    regen, again, gpu = r.by_name["spec_regen_135M"], r.by_name["spec_gpu_135M_ownref"], r.by_name["spec_gpu_135M"]
    assert r.decide(gpu)[0] == "run"
    act, why = r.decide(regen)
    assert act == "skip"                                             # the GPU run has not happened yet
    assert r.decide(regen, planned={"spec_gpu_135M"})[0] == "run"    # --list shows it as conditional
    out = tmp_path / gpu.outputs[0][0]
    res = {"machine": r.c.label + "; GPU fp32", "alpha_by_k": {}, "configs": {"greedy": {"prompts_differing_from_reference": 0}}}
    out.write_text(json.dumps(res))
    assert r.decide(gpu)[0] == "done"
    act, why = r.decide(regen)
    assert act == "skip" and "not needed" in why
    assert r.decide(again)[0] == "skip"
    res["configs"]["greedy"]["prompts_differing_from_reference"] = 3
    out.write_text(json.dumps(res))
    act, why = r.decide(regen)
    assert act == "run" and "test_only=1" in regen.cmd and "device=cuda" in regen.cmd
    assert r.decide(again)[0] == "skip"                              # needs the regenerated reference first
    (tmp_path / regen.outputs[0][0]).parent.mkdir(exist_ok=True)
    import gzip
    with gzip.open(tmp_path / regen.outputs[0][0], "wt") as f:
        json.dump({"machine": r.c.label + "; GPU fp32", "test_prompts_differing_from_reference_file": 3}, f)
    assert r.decide(regen)[0] == "done"
    act, why = r.decide(again)
    assert act == "run" and any(a.startswith("ref=") and a.endswith(regen.outputs[0][0]) for a in again.cmd) and "configs=self+context" in again.cmd


def test_a_skip_does_not_erase_a_failure_and_paths_are_scrubbed(tmp_path, monkeypatch):
    def steps(c):
        return [run_all.Step("a", "writes its output, then fails",
                             [c.py, "-c", WRITE + "sys.exit(5)\n", "results/nontarget_a.json", c.label, json.dumps({"where": str(tmp_path)})],
                             ["results/nontarget_a.json"], 30)]
    r = make(tmp_path, monkeypatch, steps)
    assert r.main() == 1
    assert status(tmp_path)[0]["a"] == "failed"
    r = make(tmp_path, monkeypatch, steps, ["--max-minutes", "1"])          # skipped this time: the estimate does not fit
    r.main()
    st, m = status(tmp_path)
    assert st["a"] == "failed" and "--max-minutes" in m["steps"]["a"]["skip_note"]
    r = make(tmp_path, monkeypatch, steps)
    assert r.decide(r.steps[0])[0] == "run"                                  # the complete-looking output is not trusted
    # the manifest and the log do not contain the repository path (it holds the account name on the laptop)
    assert str(tmp_path) not in text(tmp_path / "results" / "nontarget_run_manifest.json")
    assert "<repo>" in text(tmp_path / "results" / "nontarget_run_manifest.json")
    assert str(tmp_path) not in text(tmp_path / "logs" / "nontarget_a.log")


def test_download_resumes_and_never_keeps_a_short_file(tmp_path, monkeypatch):
    """laptop/ts_setup.http_fetch against a local server that drops the connection once: the short file must not get
    the final name, and the next call must continue from the partial file."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import ts_setup
    data = np.random.default_rng(0).integers(0, 256, size=1_500_000, dtype=np.uint8).tobytes()
    state = {"cut": 400_000, "ranges": []}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            rng = self.headers.get("Range")
            state["ranges"].append(rng)
            a, b = (rng.split("=")[1].split("-") + [""])[:2] if rng else ("0", "")
            start, end = int(a), (int(b) if b else len(data) - 1)
            if start >= len(data):
                self.send_response(416); self.end_headers(); return
            body = data[start:end + 1]
            self.send_response(206 if rng else 200)
            self.send_header("Content-Range", f"bytes {start}-{start + len(body) - 1}/{len(data)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if state["cut"]:
                body, state["cut"] = body[:state["cut"]], 0             # the connection ends early, once
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost"); monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    url = f"http://127.0.0.1:{srv.server_address[1]}/file"
    dest = str(tmp_path / "f.bin")
    try:
        with pytest.raises(IOError):
            ts_setup.http_fetch(url, dest)
        assert not os.path.exists(dest) and os.path.getsize(dest + ".part") == 400_000
        ts_setup.http_fetch(url, dest)                                      # resumes
        assert state["ranges"][-1] == "bytes=400000-"
        with open(dest, "rb") as f:
            assert f.read() == data
        assert not os.path.exists(dest + ".part")
        first = str(tmp_path / "first.bin")                                 # only the first bytes (the smoke run)
        ts_setup.http_fetch(url, first, limit=300_000)
        with open(first, "rb") as f:
            assert f.read() == data[:300_000]
        whole = str(tmp_path / "whole.bin")                                 # a complete .part that was never renamed
        with open(whole + ".part", "wb") as f:
            f.write(data)
        ts_setup.http_fetch(url, whole)
        assert os.path.getsize(whole) == len(data)
    finally:
        srv.shutdown()


def test_suspend_is_detected_and_the_step_is_repeated(tmp_path, monkeypatch):
    """a jump of the wall clock between two polls means the machine slept: the step's timings are worthless, so it is
    stopped and run again; here every poll looks like a jump, so the step ends as interrupted after three tries."""
    monkeypatch.setattr(run_all, "SUSPEND_GAP", 0.05)

    def steps(c):
        return [run_all.Step("t", "slow step", [c.py, "-c", "import time; time.sleep(30)"], ["results/nontarget_t.json"], 0.1)]
    r = make(tmp_path, monkeypatch, steps)
    assert r.main() == 1
    st, m = status(tmp_path)
    assert st["t"] == "interrupted" and m["steps"]["t"]["restarts_after_suspend"] == 3 and "suspended" in m["steps"]["t"]["note"]
    assert r.decide(r.steps[0])[0] == "run"


def test_complete_gpu_result_is_kept_when_the_process_exits_badly(tmp_path, monkeypatch):
    def steps(c):
        return [run_all.Step("t", "gpu training", [c.py, "-c", WRITE + "sys.exit(7)\n", "results/nontarget_t.json", c.label],
                             [("results/nontarget_t.json", "value")], 0.1, gpu="preferred", device="cuda",
                             fallback={"cmd": [c.py, "-c", "raise SystemExit('the fallback must not run')"], "device": "cpu", "minutes": 1, "note": "CPU"})]
    r = make(tmp_path, monkeypatch, steps, facts=dict(CLOUD, cuda_available=True))
    assert r.main() == 0
    st, m = status(tmp_path)
    assert st["t"] == "done" and "fallback_used" not in m["steps"]["t"] and m["steps"]["t"]["device"] == "cuda"
    assert "exit code 7" in m["steps"]["t"]["note"]


def test_an_error_in_the_runner_fails_one_step_not_the_run(tmp_path, monkeypatch):
    def steps(c):
        S = run_all.Step
        return [S("a", "first", writer(c, "results/nontarget_a.json"), ["results/nontarget_a.json"], 0.1),
                S("b", "second", writer(c, "results/nontarget_b.json"), ["results/nontarget_b.json"], 0.1)]
    r = make(tmp_path, monkeypatch, steps)
    real, calls = r.protect_before, []

    def locked(step):
        calls.append(step.name)
        if step.name == "a":
            raise PermissionError("[WinError 32] the file is being used by another process")
        return real(step)
    monkeypatch.setattr(r, "protect_before", locked)
    assert r.main() == 1
    st, m = status(tmp_path)
    assert st == {"a": "failed", "b": "done"} and "WinError 32" in m["steps"]["a"]["note"] and calls == ["a", "b"]


def test_only_accepts_commas_and_separate_words(tmp_path, monkeypatch):
    def steps(c):
        return [run_all.Step(n, n, writer(c, f"results/nontarget_{n}.json"), [f"results/nontarget_{n}.json"], 0.1) for n in "abc"]
    for argv in (["--only", "a,c"], ["--only", "a", "c"]):
        r = make(tmp_path, monkeypatch, steps, argv + ["--force"])
        assert r.main() == 0 and [x[0] for x in r.rows] == ["a", "c"]
    r = make(tmp_path, monkeypatch, steps, ["--skip", "a,b"])
    assert r.main() == 0 and [x[0] for x in r.rows] == ["c"]


def test_windows_only_branches_with_stand_ins(monkeypatch):
    """the registry CPU name, the power plan and the nvidia-smi line as they come on Windows, with stand-in modules
    (these branches never execute on the Linux containers)."""
    import types
    fake = types.ModuleType("winreg")
    fake.HKEY_LOCAL_MACHINE = object()
    opened = {}

    class Key:
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def OpenKey(root, sub):
        opened["sub"] = sub
        return Key()
    fake.OpenKey = OpenKey
    fake.QueryValueEx = lambda key, name: ("Intel(R) Core(TM) i5-10300H CPU @ 2.50GHz  ", 1) if name == "ProcessorNameString" else (None, 0)
    monkeypatch.setitem(sys.modules, "winreg", fake)
    monkeypatch.setattr(kit.os, "name", "nt")
    assert kit.cpu_brand() == "Intel(R) Core(TM) i5-10300H CPU @ 2.50GHz"
    assert opened["sub"].endswith(r"CentralProcessor\0")
    monkeypatch.setattr(kit, "run_text", lambda cmd, timeout=20: "Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)"
                        if cmd[0] == "powercfg" else None)
    assert kit.power_plan() == "Balanced"
    monkeypatch.setattr(kit, "run_text", lambda cmd, timeout=20: "[N/A], 37 %, 1123 MiB, 51" if cmd[0] == "nvidia-smi" else None)
    assert kit.gpu_sample() == {"power_w": None, "util_pct": None, "mem_used_mb": None, "temp_c": 51.0}
    monkeypatch.setattr(kit, "run_text", lambda cmd, timeout=20: "23.41, 87, 1502, 64" if cmd[0] == "nvidia-smi" else None)
    assert kit.gpu_sample() == {"power_w": 23.41, "util_pct": 87.0, "mem_used_mb": 1502.0, "temp_c": 64.0}
    monkeypatch.setattr(kit, "run_text", lambda cmd, timeout=20: None)
    assert kit.gpu_sample() is None and kit.power_plan() is None


def test_a_step_whose_command_changed_runs_again(tmp_path, monkeypatch):
    """after a kit update (git pull) a finished step whose command is different is not accepted as done."""
    def steps_v1(c):
        return [run_all.Step("a", "v1", writer(c, "results/nontarget_a.json", extra={"version": 1}), ["results/nontarget_a.json"], 0.1)]

    def steps_v2(c):
        return [run_all.Step("a", "v2", writer(c, "results/nontarget_a.json", extra={"version": 2}), ["results/nontarget_a.json"], 0.1)]
    assert make(tmp_path, monkeypatch, steps_v1).main() == 0
    r = make(tmp_path, monkeypatch, steps_v1)
    assert r.decide(r.steps[0])[0] == "done"
    r = make(tmp_path, monkeypatch, steps_v2)
    act, why = r.decide(r.steps[0])
    assert act == "run" and "changed" in why
    assert r.main() == 0 and jload(tmp_path / "results" / "nontarget_a.json")["version"] == 2
    # a different machine label alone (e.g. another torch version in it) is not a changed command
    r = make(tmp_path, monkeypatch, steps_v2, facts=dict(CLOUD, torch="2.99"))
    assert r.decide(r.steps[0])[0] == "done"
