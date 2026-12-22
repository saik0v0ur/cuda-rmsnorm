"""Evaluator for candidate RMSNorm kernels: a template for a self-contained Kaggle script.

agent.py (or agent/push_test.py) calls fill() to embed a JSON list of candidate
CUDA sources, and pushes the result to Kaggle as one script. The filled script
needs no repo clone and no network: it uses the torch already on Kaggle and
does not install vllm.

Every candidate is the full source of a kernel file with the same interface as
kernels/rmsnorm_fp16.cu, rmsnorm_fp16(x, weight, eps) -> Tensor, built with
torch.utils.cpp_extension.load_inline. fill() always puts the seed kernel first,
as candidate 0, so every speedup compares kernels on the same GPU in the same
session.

Each candidate runs in its own subprocess (this file again, with --child),
with TIMEOUT_S for everything: compile, check and timing. The child
  1. compiles; on failure keeps the last ERROR_LINES lines of the compiler output
  2. checks every size against the PyTorch reference (atol 1e-2, rtol 2e-3),
     plus output shape, dtype and device, no NaN or inf, and inputs unchanged
  3. if every size passes, times every size as run_vllm_swap/swap.py does:
     CUDA events around a loop of 200 calls, 10 repeats, median and spread
A child that crashes, hangs or is killed is recorded, never fatal: the parent
never touches the GPU itself.

Writes /kaggle/working/results.json (rewritten after every candidate, so a
partial run still leaves results) and one log per candidate in
/kaggle/working/eval_logs/. Status per candidate: ok, compile_error,
wrong_output, timeout or crash. Environment variables are never printed.
"""
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

# fill() replaces this line with the JSON list of {"name", "source"} candidates.
CANDIDATES_JSON = "__CANDIDATES_JSON__"

OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working"))
DEVICE = os.environ.get("EVAL_DEVICE", "cuda")  # only changed to test off-GPU
TIMEOUT_S = 120
TUNING_HIDDEN = [896, 4096]
HELDOUT_HIDDEN = [2048, 900]  # 900 is not divisible by 8
TOKENS = [1, 64, 1024]
EPS = 1e-6  # Qwen2.5's rms_norm_eps
ATOL, RTOL = 1e-2, 2e-3
BENCH_CALLS, BENCH_REPEATS = 200, 10
ERROR_LINES, ERROR_CHARS = 40, 4000
PROBE_TIMEOUT_S = 60
DECLARATION = "torch::Tensor rmsnorm_fp16(torch::Tensor x, torch::Tensor weight, double eps);"

# Credential shapes fill() refuses to embed: a Kaggle key (32 hex digits),
# common provider key prefixes, and any long quoted value assigned to a
# key/secret/token/password name.
SECRET_PATTERNS = [
    r"\b[0-9a-f]{32}\b",
    r"\bsk-[A-Za-z0-9_-]{20,}",
    r"\bAKIA[0-9A-Z]{16}\b",
    r"\bgh[pousr]_[A-Za-z0-9]{30,}",
    r"\bKGAT_[A-Za-z0-9]{16,}",
    r"(?i)\b(\w*_)?(api[_-]?key|key|secret|token|password)\s*[:=]\s*[\"'][^\"'\s]{16,}[\"']",
]


# ------------------------------------------------------------------ filling

def find_secrets(text):
    """Names of the SECRET_PATTERNS that match text (never the matches)."""
    return [p for p in SECRET_PATTERNS if re.search(p, text)]


def fill(candidates, seed_source, template_text=None):
    """Return this template with the seed as candidate 0 and then `candidates`
    embedded. Each candidate is a source string or a {"name", "source"} dict."""
    marker = 'CANDIDATES_JSON = "__CANDIDATES' + '_JSON__"'  # split so only the real line matches
    text = template_text if template_text is not None else Path(__file__).read_text()
    if text.count(marker) != 1:
        raise ValueError("template must contain the CANDIDATES_JSON placeholder line exactly once")
    entries = [{"name": "seed", "source": seed_source}]
    for i, c in enumerate(candidates, 1):
        entry = {"name": f"candidate_{i}", "source": c} if isinstance(c, str) else dict(c)
        if not isinstance(entry.get("source"), str) or not entry["source"].strip():
            raise ValueError(f"candidate {i} has no source")
        entries.append({"name": str(entry.get("name", f"candidate_{i}")), "source": entry["source"]})
    filled = text.replace(marker, "CANDIDATES_JSON = " + repr(json.dumps(entries)))
    found = find_secrets(filled)
    if found:
        raise ValueError(f"refusing to fill: text matches credential patterns {found}")
    return filled


def load_candidates():
    if CANDIDATES_JSON == "__CANDIDATES" + "_JSON__":
        sys.exit("this is the unfilled template: fill it with fill() first")
    return json.loads(CANDIDATES_JSON)


# ------------------------------------------------------------------ helpers

def tail(text, lines=ERROR_LINES, chars=ERROR_CHARS):
    """Last `lines` lines of text, at most `chars` characters."""
    kept = "\n".join(str(text).rstrip().splitlines()[-lines:])
    return kept if len(kept) <= chars else "..." + kept[-chars:]


def size_key(tokens, hidden):
    return f"{tokens}x{hidden}"


def all_sizes():
    """(tokens, hidden, set) for every checked and timed size."""
    return [(t, h, s) for s, hs in (("tuning", TUNING_HIDDEN), ("heldout", HELDOUT_HIDDEN))
            for h in hs for t in TOKENS]


def write_json(path, data):
    """Write atomically, so a reader never sees half a file."""
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


# ------------------------------------------------------------------ child

def reference(x, weight, eps):
    import torch

    x32 = x.float()
    return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)).to(torch.float16) * weight


def sync():
    import torch

    if DEVICE == "cuda":
        torch.cuda.synchronize()


def compile_candidate(source, index):
    """Build with load_inline. Raises with the compiler output on failure."""
    import shutil
    from torch.utils.cpp_extension import is_ninja_available, load_inline

    if not shutil.which("nvcc") and os.path.isdir("/usr/local/cuda/bin"):
        os.environ["PATH"] = "/usr/local/cuda/bin" + os.pathsep + os.environ.get("PATH", "")
    if not is_ninja_available():
        # Internet is off on the evaluation kernel, so installing it is not an option.
        raise RuntimeError("ninja is not available; load_inline cannot build")
    build_dir = tempfile.mkdtemp(prefix=f"cand{index}_build_")
    # verbose=False makes load_inline put the compiler output in the exception.
    return load_inline(name=f"cand{index}_ext", cpp_sources=DECLARATION, cuda_sources=source,
                       functions=["rmsnorm_fp16"], extra_cuda_cflags=["-O3"],
                       build_directory=build_dir, verbose=False)


def cuda_usable():
    """After a candidate raised: is the CUDA context still usable?"""
    import torch

    try:
        sync()
        (torch.ones(8, device=DEVICE) * 2).sum().item()
        sync()
        return True
    except Exception:
        return False


def check_size(ext, tokens, hidden):
    """One size against the reference. Returns a dict; raises only if the
    candidate's call raised (the caller decides whether that is a crash)."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(1000 * hidden + tokens)
    x = torch.randn(tokens, hidden, generator=gen).to(DEVICE, torch.float16)
    weight = (torch.rand(hidden, generator=gen) + 0.5).to(DEVICE, torch.float16)
    x_before, w_before = x.clone(), weight.clone()
    expected = reference(x, weight, EPS)

    y = ext.rmsnorm_fp16(x, weight, EPS)
    sync()

    row = {"tokens": tokens, "hidden": hidden, "passed": False}
    if not isinstance(y, torch.Tensor):
        return {**row, "reason": f"returned {type(y).__name__}, not a Tensor"}
    if tuple(y.shape) != (tokens, hidden):
        return {**row, "reason": f"shape {tuple(y.shape)}, expected {(tokens, hidden)}"}
    if y.dtype != torch.float16:
        return {**row, "reason": f"dtype {y.dtype}, expected torch.float16"}
    if y.device != x.device:
        return {**row, "reason": f"device {y.device}, expected {x.device}"}
    if not torch.equal(x, x_before) or not torch.equal(weight, w_before):
        return {**row, "reason": "modified its input"}
    bad = int((~torch.isfinite(y)).sum().item())
    if bad:
        return {**row, "reason": f"{bad} NaN/inf values in the output"}
    err = (y.float() - expected.float()).abs()
    allowed = ATOL + RTOL * expected.float().abs()
    mismatches = int((err > allowed).sum().item())
    row.update(max_abs_err=float(err.max().item()) if err.numel() else 0.0, mismatches=mismatches)
    if mismatches:
        return {**row, "reason": f"{mismatches} of {y.numel()} values outside "
                                 f"atol {ATOL} + rtol {RTOL}"}
    return {**row, "passed": True}


def loop_us(fn, x, w):
    """Same as run_vllm_swap/swap.py: CUDA events around BENCH_CALLS calls."""
    import torch

    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(BENCH_CALLS):
        fn(x, w)
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 1000.0 / BENCH_CALLS


def bench_size(ext, tokens, hidden):
    import torch

    torch.manual_seed(0)
    weight = (torch.rand(hidden, device=DEVICE) + 0.5).half()
    x = torch.randn(tokens, hidden, device=DEVICE, dtype=torch.float16)

    def mine(x, w):
        return ext.rmsnorm_fp16(x, w, EPS)

    loop_us(mine, x, weight)  # warm-up
    times = [loop_us(mine, x, weight) for _ in range(BENCH_REPEATS)]
    med = statistics.median(times)
    return {"median_us": round(med, 3), "min_us": round(min(times), 3),
            "max_us": round(max(times), 3),
            "spread_pct": round(100 * (max(times) - min(times)) / med, 1)}


def child(index, result_path):
    """Evaluate one candidate, saving progress to result_path after every
    phase so the parent knows how far a hung or crashed child got."""
    result = {"phase": "compile"}
    save = lambda: write_json(result_path, result)  # noqa: E731
    save()
    source = load_candidates()[index]["source"]

    start = time.perf_counter()
    try:
        ext = compile_candidate(source, index)
    except Exception as exc:
        result.update(status="compile_error", error=tail(str(exc) or traceback.format_exc()),
                      compile_s=round(time.perf_counter() - start, 1))
        save()
        return
    result["compile_s"] = round(time.perf_counter() - start, 1)

    import torch

    result["phase"] = "check"
    if DEVICE == "cuda":
        result.update(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                      cuda=torch.version.cuda)
    save()
    checks, raised = [], []
    for tokens, hidden, which in all_sizes():
        try:
            row = check_size(ext, tokens, hidden)
        except Exception:
            text = traceback.format_exc()
            row = {"tokens": tokens, "hidden": hidden, "passed": False,
                   "reason": "raised: " + tail(text, lines=3, chars=500)}
            raised.append(text)
            if not cuda_usable():
                checks.append({**row, "set": which})
                result.update(checks=checks, status="crash",
                              error=tail("CUDA context unusable after the candidate raised:\n"
                                         + text))
                save()
                return
        checks.append({**row, "set": which})
        result["checks"] = checks
        save()

    failed = [c for c in checks if not c["passed"]]
    if failed:
        lines = [f"{c['tokens']}x{c['hidden']} ({c['set']}): {c['reason']}" for c in failed]
        if raised:
            lines += ["", "first exception:", raised[0]]
        result.update(status="wrong_output", error=tail("\n".join(lines)))
        save()
        return

    result["phase"] = "timing"
    save()
    timings = {}
    try:
        for tokens, hidden, which in all_sizes():
            timings[size_key(tokens, hidden)] = {"tokens": tokens, "hidden": hidden, "set": which,
                                                 **bench_size(ext, tokens, hidden)}
            result["timings"] = timings
            save()
    except Exception:
        result.update(status="crash", error=tail("raised while timing:\n" + traceback.format_exc()))
        save()
        return
    result.update(status="ok", phase="done")
    save()


# ------------------------------------------------------------------ parent

def kill_group(proc):
    """Kill the child and everything it started (nvcc, ninja)."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=30)
        return True
    except subprocess.TimeoutExpired:
        return False  # stuck in the driver; leave it and carry on


def run_child(args, log_path, timeout):
    """Run this file with args in a new process group. Returns (exit code or
    None if it timed out, reaped)."""
    with open(log_path, "w") as log:
        proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), *args],
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return proc.wait(timeout=timeout), True
        except subprocess.TimeoutExpired:
            return None, kill_group(proc)


def gpu_probe(log_dir, label):
    """Can a fresh process still use the GPU? Run after a timeout or crash."""
    code, _ = run_child(["--probe"], log_dir / f"probe_after_{label}.log", PROBE_TIMEOUT_S)
    return code == 0


def probe():
    import torch

    (torch.ones(1024, device=DEVICE) * 2).sum().item()
    sync()


def evaluate_one(index, candidate, log_dir, work_dir):
    result_path = work_dir / f"result_{index}.json"
    log_path = log_dir / f"candidate_{index}.log"
    start = time.perf_counter()
    code, reaped = run_child(["--child", str(index), str(result_path)], log_path, TIMEOUT_S)
    seconds = round(time.perf_counter() - start, 1)
    try:
        r = json.loads(result_path.read_text())
    except (OSError, ValueError):
        r = {}
    log_tail = tail(log_path.read_text(errors="replace")) if log_path.exists() else ""

    out = {"index": index, "name": candidate["name"], "seconds": seconds, "exit_code": code}
    if code is None:
        phase = r.get("phase", "start")
        out.update(status="timeout", error=tail(f"killed after {TIMEOUT_S} s in phase '{phase}'"
                                                 + ("" if reaped else " (process not reaped)")
                                                 + ("\n" + log_tail if log_tail else "")))
    elif r.get("status"):
        out.update(status=r["status"], error=r.get("error", ""))
    else:
        how = f"killed by signal {-code}" if code < 0 else f"exit code {code}"
        out.update(status="crash", error=tail(f"child ended with {how} in phase "
                                              f"'{r.get('phase', 'start')}' and no result"
                                              + ("\n" + log_tail if log_tail else "")))
    for key in ("compile_s", "gpu", "torch", "cuda", "checks", "timings"):
        if key in r:
            out[key] = r[key]
    return out


def add_speedups(results):
    """speedup_vs_0 per size (candidate 0's median / this median), and the
    geometric mean of it over the tuning and held-out sizes."""
    base = results[0].get("timings") if results and results[0]["status"] == "ok" else None
    for r in results:
        r["speedup_vs_0"] = {}
        r["geomean_speedup_vs_0"] = {"tuning": None, "heldout": None}
        if not base or r["status"] != "ok":
            continue
        by_set = {"tuning": [], "heldout": []}
        for key, t in r["timings"].items():
            s = base[key]["median_us"] / t["median_us"]
            r["speedup_vs_0"][key] = round(s, 3)
            by_set[t["set"]].append(s)
        for which, values in by_set.items():
            if values:
                r["geomean_speedup_vs_0"][which] = round(
                    math.exp(sum(map(math.log, values)) / len(values)), 3)


def report(results, path):
    print(f"\n{'#':>2} {'name':24s} {'status':13s} {'time':>7s}  geomean vs 0 (tuning / held-out)")
    for r in results:
        g = r.get("geomean_speedup_vs_0", {})
        fmt = lambda v: "-" if v is None else f"{v:.3f}x"  # noqa: E731
        print(f"{r['index']:2d} {r['name'][:24]:24s} {r['status']:13s} {r['seconds']:6.1f}s  "
              f"{fmt(g.get('tuning'))} / {fmt(g.get('heldout'))}")
    print(f"\nwrote {path}", flush=True)


def evaluate_all():
    candidates = load_candidates()
    OUT.mkdir(parents=True, exist_ok=True)
    log_dir = OUT / "eval_logs"
    log_dir.mkdir(exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="eval_"))
    path = OUT / "results.json"
    summary = {"timeout_s": TIMEOUT_S, "atol": ATOL, "rtol": RTOL, "eps": EPS,
               "bench_calls": BENCH_CALLS, "bench_repeats": BENCH_REPEATS,
               "sizes": [{"tokens": t, "hidden": h, "set": s} for t, h, s in all_sizes()],
               "candidates": []}
    print(f"{len(candidates)} candidates; candidate 0 is the seed", flush=True)
    for i, candidate in enumerate(candidates):
        print(f"\n=== candidate {i} ({candidate['name']})", flush=True)
        r = evaluate_one(i, candidate, log_dir, work_dir)
        if r["status"] in ("timeout", "crash"):
            r["gpu_ok_after"] = gpu_probe(log_dir, i)
        print(f"=== candidate {i}: {r['status']} after {r['seconds']} s", flush=True)
        if r["status"] != "ok" and r.get("error"):
            print(tail(r["error"], lines=10, chars=1500), flush=True)
        for key in ("gpu", "torch", "cuda"):
            if key in r and key not in summary:
                summary[key] = r[key]
        summary["candidates"].append(r)
        add_speedups(summary["candidates"])
        write_json(path, summary)
    report(summary["candidates"], path)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        child(int(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1:] == ["--probe"]:
        probe()
    else:
        evaluate_all()
