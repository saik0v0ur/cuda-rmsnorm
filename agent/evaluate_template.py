"""Evaluator for candidate RMSNorm kernels: a template for a self-contained Kaggle script.

agent.py (or agent/push_test.py) calls fill() to embed a JSON list of candidate
CUDA sources, and pushes the result to Kaggle as one script. The filled script
needs no repo clone and no network: it uses the torch already on Kaggle and
does not install vllm.

Every candidate is the full source of a kernel file with the same interface as
kernels/rmsnorm_fp16.cu, rmsnorm_fp16(x, weight, eps) -> Tensor, built with
torch.utils.cpp_extension.load_inline. fill() always puts the seed kernel first
(candidate 0) and an unchanged copy of it second (candidate 1, the control),
so every run measures its own noise.

Each candidate gets two subprocesses (this file again), so a crash or hang
never takes down the run, and the parent never touches the GPU itself:
  --compile  (COMPILE_TIMEOUT_S) build with load_inline; on failure keep the
             last ERROR_LINES lines of compiler output
  --eval     (EVAL_TIMEOUT_S) load the built candidate and the built seed (no
             rebuild), then
               check: every size, CHECK_SEEDS random inputs each, against the
               PyTorch reference (atol 1e-2, rtol 2e-3), plus output shape,
               dtype and device, no NaN or inf, inputs unchanged. Before every
               call the output-sized block is filled with NaN and freed, so a
               kernel that skips writing cannot pass on a stale buffer.
               time: if every check passes, the TIMED sizes, candidate and
               seed alternating in ABBA blocks of BENCH_CALLS calls inside this
               one process, so GPU clock drift cancels in the ratio.
After a timeout or crash a fresh process checks that the GPU still works.

Scoring: a TIMED size counts only if the seed takes >= MIN_SEED_US there
(measured in candidate 0's run). A candidate is "better" only if its geomean
speedup over those sizes is >= BETTER_MIN and beats the control's by >=
BETTER_MARGIN.

Writes /kaggle/working/results.json (rewritten after every candidate, so a
partial run still leaves results) and per-phase logs in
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
COMPILE_TIMEOUT_S = 240
EVAL_TIMEOUT_S = 90  # check + timing
PROBE_TIMEOUT_S = 60
# (tokens, hidden, set). Timed and scored, if the seed takes >= MIN_SEED_US:
TIMED = [(1024, 4096, "tuning"), (4096, 4096, "tuning"), (4096, 896, "tuning"),
         (2048, 2048, "heldout"), (4096, 900, "heldout")]  # 900 is not divisible by 8
# Checked for correctness only, never timed:
CHECK_ONLY = [(1, 896, "tuning"), (64, 896, "tuning"), (1, 4096, "tuning"),
              (64, 4096, "tuning"), (1, 2048, "heldout"), (1, 900, "heldout")]
CHECK_SEEDS = 3
MIN_SEED_US = 30.0
BETTER_MIN, BETTER_MARGIN = 1.05, 0.03
SEED_INDEX, CONTROL_INDEX = 0, 1
EPS = 1e-6  # Qwen2.5's rms_norm_eps
ATOL, RTOL = 1e-2, 2e-3
BENCH_CALLS, BENCH_REPEATS = 200, 10  # BENCH_REPEATS blocks of each kernel per size
ERROR_LINES, ERROR_CHARS = 40, 4000
COMPILE_TAIL_LINES, COMPILE_ERROR_CHARS = 10, 1500
# Long build command lines left out of compile errors. Ninja numbers every
# step ([1/3], [2/3], ...), and each of those lines is a full command too.
COMMAND_PREFIXES = ("/usr/local/cuda/bin/nvcc", "c++ -MMD")
NINJA_STEP = re.compile(r"^\[\d+/\d+\]")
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
    """Return this template with the seed (0), the seed again as the control (1),
    then `candidates` embedded. Each candidate is a source string or a
    {"name", "source"} dict."""
    marker = 'CANDIDATES_JSON = "__CANDIDATES' + '_JSON__"'  # split so only the real line matches
    text = template_text if template_text is not None else Path(__file__).read_text()
    if text.count(marker) != 1:
        raise ValueError("template must contain the CANDIDATES_JSON placeholder line exactly once")
    entries = [{"name": "seed", "source": seed_source},
               {"name": "seed_copy", "source": seed_source}]
    for i, c in enumerate(candidates, len(entries)):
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


def compile_error_text(output):
    """The compiler output cut down for the agent: every line containing
    "error" (nvcc, ptxas or c++), de-duplicated, then the last
    COMPILE_TAIL_LINES lines, without the long build command lines, at most
    COMPILE_ERROR_CHARS characters."""
    # load_inline puts its message and ninja's first step on one line:
    # "Error building extension 'x': [1/3] c++ -MMD ...". Split them.
    output = re.sub(r"(Error building extension '[^']*':) *", "\\1\n", str(output))
    lines = [line.rstrip() for line in output.splitlines()]
    lines = [line for line in lines if line.strip() and not NINJA_STEP.match(line.lstrip())
             and not line.lstrip().startswith(COMMAND_PREFIXES)]
    errors = list(dict.fromkeys(line for line in lines if "error" in line.lower()))
    text = "\n".join(errors + ["--- last lines of output ---"] + lines[-COMPILE_TAIL_LINES:])
    return text if len(text) <= COMPILE_ERROR_CHARS else text[:COMPILE_ERROR_CHARS - 3] + "..."


def write_json(path, data):
    """Write atomically, so a reader never sees half a file."""
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def geomean(values):
    return math.exp(sum(map(math.log, values)) / len(values)) if values else None


# ------------------------------------------------------------------ children

def reference(x, weight, eps):
    import torch

    x32 = x.float()
    return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)).to(torch.float16) * weight


def sync():
    import torch

    if DEVICE == "cuda":
        torch.cuda.synchronize()


def load_ext(index, build_dir):
    """Build (or, if build_dir already holds this exact build, just load)
    candidate `index`. Raises with the compiler output on failure."""
    import shutil
    from torch.utils.cpp_extension import is_ninja_available, load_inline

    if not shutil.which("nvcc") and os.path.isdir("/usr/local/cuda/bin"):
        os.environ["PATH"] = "/usr/local/cuda/bin" + os.pathsep + os.environ.get("PATH", "")
    if not is_ninja_available():
        # Internet is off on the evaluation kernel, so installing it is not an option.
        raise RuntimeError("ninja is not available; load_inline cannot build")
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    # Same name, sources and flags in the same directory: the second call finds
    # ninja's outputs up to date and only loads the module.
    # verbose=False makes load_inline put the compiler output in the exception.
    return load_inline(name=f"cand{index}_ext", cpp_sources=DECLARATION,
                       cuda_sources=load_candidates()[index]["source"],
                       functions=["rmsnorm_fp16"], extra_cuda_cflags=["-O3"],
                       build_directory=str(build_dir), verbose=False)


def child_compile(index, build_dir, result_path):
    result = {"phase": "compile"}
    write_json(result_path, result)
    start = time.perf_counter()
    try:
        load_ext(index, build_dir)
        result["status"] = "compiled"
    except Exception as exc:
        result.update(status="compile_error",
                      error=compile_error_text(str(exc) or traceback.format_exc()))
    result["compile_s"] = round(time.perf_counter() - start, 1)
    write_json(result_path, result)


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


def check_size(ext, tokens, hidden, seed):
    """One size and input seed against the reference. Returns a dict; raises
    only if the candidate's call raised (the caller decides what that means)."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(tokens, hidden, generator=gen).to(DEVICE, torch.float16)
    weight = (torch.rand(hidden, generator=gen) + 0.5).to(DEVICE, torch.float16)
    x_before, w_before = x.clone(), weight.clone()
    expected = reference(x, weight, EPS)

    # Hand the allocator an output-sized block full of NaN, so the candidate's
    # output most likely reuses it: unwritten elements then fail the check.
    poison = torch.full((tokens, hidden), float("nan"), device=DEVICE, dtype=torch.float16)
    del poison
    y = ext.rmsnorm_fp16(x, weight, EPS)
    sync()

    row = {"tokens": tokens, "hidden": hidden, "seed": seed, "passed": False}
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


def spread_pct(values):
    return round(100 * (max(values) - min(values)) / statistics.median(values), 1)


def ab_time(seed_ext, cand_ext, tokens, hidden):
    """Seed (A) and candidate (B) in ABBA order, BENCH_REPEATS blocks each, so
    a slow drift in GPU clocks hits both equally."""
    import torch

    torch.manual_seed(0)
    weight = (torch.rand(hidden, device=DEVICE) + 0.5).half()
    x = torch.randn(tokens, hidden, device=DEVICE, dtype=torch.float16)
    fns = {"a": lambda x, w: seed_ext.rmsnorm_fp16(x, w, EPS),
           "b": lambda x, w: cand_ext.rmsnorm_fp16(x, w, EPS)}
    loop_us(fns["a"], x, weight)  # warm-up
    loop_us(fns["b"], x, weight)
    times = {"a": [], "b": []}
    for r in range(BENCH_REPEATS):
        for which in ("ab" if r % 2 == 0 else "ba"):
            times[which].append(loop_us(fns[which], x, weight))
    a, b = times["a"], times["b"]
    ratios = [ta / tb for ta, tb in zip(a, b)]  # per adjacent pair
    return {"seed_median_us": round(statistics.median(a), 3),
            "median_us": round(statistics.median(b), 3),
            "speedup": round(statistics.median(a) / statistics.median(b), 4),
            "pair_speedup_min": round(min(ratios), 4), "pair_speedup_max": round(max(ratios), 4),
            "pair_spread_pct": spread_pct(ratios),
            "seed_spread_pct": spread_pct(a), "spread_pct": spread_pct(b)}


def child_eval(index, build_dir, seed_dir, result_path):
    """Check, then time against the seed. Progress is saved after every step
    so the parent knows how far a hung or crashed child got."""
    result = {"phase": "load"}
    save = lambda: write_json(result_path, result)  # noqa: E731
    save()
    try:
        ext = load_ext(index, build_dir)
        seed_ext = None if seed_dir == "-" else (
            ext if index == SEED_INDEX else load_ext(SEED_INDEX, seed_dir))
    except Exception:
        result.update(status="crash", error=tail("loading the built module failed:\n"
                                                 + traceback.format_exc()))
        save()
        return

    import torch

    result["phase"] = "check"
    if DEVICE == "cuda":
        result.update(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                      cuda=torch.version.cuda)
    save()
    checks, raised = [], []
    for tokens, hidden, which in CHECK_ONLY + TIMED:
        for s in range(CHECK_SEEDS):
            seed = 1_000_003 * s + 10_007 * tokens + hidden
            try:
                row = check_size(ext, tokens, hidden, seed)
            except Exception:
                text = traceback.format_exc()
                row = {"tokens": tokens, "hidden": hidden, "seed": seed, "passed": False,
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
        lines = [f"{c['tokens']}x{c['hidden']} ({c['set']}, seed {c['seed']}): {c['reason']}"
                 for c in failed]
        if raised:
            lines += ["", "first exception:", raised[0]]
        result.update(status="wrong_output", error=tail("\n".join(lines)))
        save()
        return

    if seed_ext is None:
        result.update(status="ok", phase="done", note="seed unavailable: checked, not timed")
        save()
        return
    result["phase"] = "timing"
    save()
    timings = {}
    try:
        for tokens, hidden, which in TIMED:
            timings[size_key(tokens, hidden)] = {"tokens": tokens, "hidden": hidden, "set": which,
                                                 **ab_time(seed_ext, ext, tokens, hidden)}
            result["timings"] = timings
            save()
    except Exception:
        result.update(status="crash", error=tail("raised while timing:\n" + traceback.format_exc()))
        save()
        return
    result.update(status="ok", phase="done")
    save()


def probe():
    import torch

    (torch.ones(1024, device=DEVICE) * 2).sum().item()
    sync()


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


def run_phase(phase, args, index, log_dir, work_dir, timeout):
    """One child phase. Returns (status or None, result dict, failure text)."""
    result_path = work_dir / f"result_{index}_{phase}.json"
    log_path = log_dir / f"candidate_{index}_{phase}.log"
    code, reaped = run_child([f"--{phase}", str(index), *args, str(result_path)],
                             log_path, timeout)
    try:
        r = json.loads(result_path.read_text())
    except (OSError, ValueError):
        r = {}
    log_tail = tail(log_path.read_text(errors="replace")) if log_path.exists() else ""
    where = f"in phase '{r.get('phase', 'start')}'"
    if code is None:
        text = f"killed after {timeout} s {where}" + ("" if reaped else " (process not reaped)")
        return "timeout", r, tail(text + ("\n" + log_tail if log_tail else ""))
    if r.get("status"):
        return r["status"], r, r.get("error", "")
    how = f"killed by signal {-code}" if code < 0 else f"exit code {code}"
    text = f"child ended with {how} {where} and no result"
    return "crash", r, tail(text + ("\n" + log_tail if log_tail else ""))


def evaluate_one(index, candidate, log_dir, work_dir, seed_dir):
    build_dir = work_dir / f"build_{index}"
    out = {"index": index, "name": candidate["name"]}
    start = time.perf_counter()
    status, r, error = run_phase("compile", [str(build_dir)], index, log_dir, work_dir,
                                 COMPILE_TIMEOUT_S)
    out["compile_s"] = r.get("compile_s", round(time.perf_counter() - start, 1))
    if status == "compiled":
        if index == SEED_INDEX:
            seed_dir = build_dir
        status, r, error = run_phase("eval", [str(build_dir), str(seed_dir or "-")], index,
                                     log_dir, work_dir, EVAL_TIMEOUT_S)
        if status == "timeout":
            error = error.replace("killed after", "killed in check+timing after", 1)
    elif status == "timeout":
        error = error.replace("killed after", "killed while compiling after", 1)
    out.update(status=status, error=error, seconds=round(time.perf_counter() - start, 1))
    for key in ("gpu", "torch", "cuda", "note", "checks", "timings"):
        if key in r:
            out[key] = r[key]
    return out


def score(results):
    """Pick the scored sizes from the seed's own run, then the geomean speedup
    of every timed candidate over them, and whether it counts as better."""
    seed = results[SEED_INDEX] if results else None
    base = seed.get("timings") if seed and seed["status"] == "ok" else None
    scored = [] if not base else [k for k, t in base.items()
                                  if t["seed_median_us"] >= MIN_SEED_US]
    control = results[CONTROL_INDEX] if len(results) > CONTROL_INDEX else None
    for r in results:
        t = r.get("timings") if r["status"] == "ok" else None
        r["speedup"] = {k: v["speedup"] for k, v in t.items()} if t else {}
        r["score"] = None
        if not t or not scored:
            continue
        vals = [t[k]["speedup"] for k in scored if k in t]
        by_set = {s: geomean([t[k]["speedup"] for k in scored if k in t and t[k]["set"] == s])
                  for s in ("tuning", "heldout")}
        r["score"] = {"geomean_speedup": round(geomean(vals), 4),
                      "geomean_tuning": by_set["tuning"] and round(by_set["tuning"], 4),
                      "geomean_heldout": by_set["heldout"] and round(by_set["heldout"], 4),
                      "speedup_min": round(min(vals), 4), "speedup_max": round(max(vals), 4),
                      "max_pair_spread_pct": max(t[k]["pair_spread_pct"] for k in scored if k in t)}
    control_g = (control or {}).get("score") and control["score"]["geomean_speedup"]
    for r in results:
        if r["index"] in (SEED_INDEX, CONTROL_INDEX):
            r["better"] = None  # not a candidate
        else:
            g = r["score"] and r["score"]["geomean_speedup"]
            r["better"] = bool(g and control_g and g >= BETTER_MIN
                               and g >= control_g + BETTER_MARGIN)
    excluded = {} if not base else {k: t["seed_median_us"] for k, t in base.items()
                                    if k not in scored}
    return {"scored_sizes": scored, "excluded_sizes_seed_us": excluded,
            "control_geomean": control_g}


def report(summary, path):
    print(f"\nscored sizes: {', '.join(summary['scored_sizes']) or 'none'}"
          f"   control geomean: {summary['control_geomean']}")
    print(f"{'#':>2} {'name':24s} {'status':13s} {'time':>7s}  geomean (range)          better")
    for r in summary["candidates"]:
        s = r.get("score")
        g = "-" if not s else (f"{s['geomean_speedup']:.3f}x "
                               f"({s['speedup_min']:.3f}-{s['speedup_max']:.3f})")
        better = "-" if r.get("better") is None else ("YES" if r["better"] else "no")
        print(f"{r['index']:2d} {r['name'][:24]:24s} {r['status']:13s} {r['seconds']:6.1f}s  "
              f"{g:24s} {better}")
    print(f"\nwrote {path}", flush=True)


def evaluate_all():
    candidates = load_candidates()
    OUT.mkdir(parents=True, exist_ok=True)
    log_dir = OUT / "eval_logs"
    log_dir.mkdir(exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="eval_"))
    path = OUT / "results.json"
    summary = {"compile_timeout_s": COMPILE_TIMEOUT_S, "eval_timeout_s": EVAL_TIMEOUT_S,
               "atol": ATOL, "rtol": RTOL, "eps": EPS, "check_seeds": CHECK_SEEDS,
               "bench_calls": BENCH_CALLS, "bench_repeats": BENCH_REPEATS,
               "min_seed_us": MIN_SEED_US, "better_rule": {
                   "min_geomean": BETTER_MIN, "margin_over_control": BETTER_MARGIN},
               "control_index": CONTROL_INDEX,
               "timed_sizes": [{"tokens": t, "hidden": h, "set": s} for t, h, s in TIMED],
               "check_only_sizes": [{"tokens": t, "hidden": h, "set": s}
                                    for t, h, s in CHECK_ONLY],
               "candidates": []}
    print(f"{len(candidates)} candidates; 0 is the seed, {CONTROL_INDEX} the control copy",
          flush=True)
    seed_dir = None
    for i, candidate in enumerate(candidates):
        print(f"\n=== candidate {i} ({candidate['name']})", flush=True)
        r = evaluate_one(i, candidate, log_dir, work_dir, seed_dir)
        if i == SEED_INDEX and r["status"] == "ok":
            seed_dir = work_dir / f"build_{i}"
        if r["status"] in ("timeout", "crash"):
            r["gpu_ok_after"] = run_child(["--probe"], log_dir / f"probe_after_{i}.log",
                                          PROBE_TIMEOUT_S)[0] == 0
            print(f"GPU usable afterwards: {r['gpu_ok_after']}", flush=True)
        print(f"=== candidate {i}: {r['status']} after {r['seconds']} s "
              f"(compile {r['compile_s']} s)", flush=True)
        if r["status"] != "ok" and r.get("error"):
            print(tail(r["error"], lines=10, chars=1500), flush=True)
        for key in ("gpu", "torch", "cuda"):
            if key in r and key not in summary:
                summary[key] = r[key]
        summary["candidates"].append(r)
        summary.update(score(summary["candidates"]))
        write_json(path, summary)
    report(summary, path)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "--compile":
        child_compile(int(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
    elif mode == "--eval":
        child_eval(int(sys.argv[2]), sys.argv[3], sys.argv[4], Path(sys.argv[5]))
    elif mode == "--probe":
        probe()
    else:
        evaluate_all()
