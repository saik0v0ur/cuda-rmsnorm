"""Kaggle script: swap kernels/rmsnorm_fp16.cu into vLLM's rms_norm and measure it.

Installs vllm, builds the kernel with load_inline against the torch vllm
installed, then, in one process:
  1. counts calls to every implementation behind ir.ops.rms_norm and
     ir.ops.fused_add_rms_norm while generating 128 tokens for 4 prompts
  2. registers the kernel as a new rms_norm implementation, first in priority
     (or, if that is refused or not reached, overwrites the vllm_c impl_fn)
  3. one flag, USE_MINE, picks between the kernel and torch.ops._C.rms_norm
     inside that implementation, so the flag is the only difference between modes
  4. microbenchmarks the kernel against torch.ops._C.rms_norm at hidden = 896
  5. times generation in alternating rounds (stock, mine, x3), then one round
     with the implementation removed, to measure the cost of the wrapper itself
  6. compares generated text: mine vs stock, and both vs the committed baseline

Writes summary.txt, calls.csv, microbench.csv, e2e.csv and text_compare.csv to
/kaggle/working. No generated text or token ids are printed or written: only
counts and the token position where outputs first differ.

The engine runs in this process (VLLM_ENABLE_V1_MULTIPROCESSING=0), which is
what lets the patches below reach the model.
"""
import csv
import json
import os
import site
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import time
import traceback
from pathlib import Path

REPO = "https://github.com/saik0v0ur/cuda-rmsnorm"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working"))
MY_IMPL = "cuda_rmsnorm_fp16"
MAX_TOKENS = 128
COUNT_PROMPTS = 4
BENCH_HIDDEN = 896
BENCH_TOKENS = [1, 8, 64, 1024]
BENCH_CALLS, BENCH_REPEATS = 200, 10
EPS = 1e-6  # Qwen2.5's rms_norm_eps
DEVICE = "cuda"
ROUNDS = ["stock", "mine", "stock", "mine", "stock", "mine", "no_impl"]
DECLARATION = "torch::Tensor rmsnorm_fp16(torch::Tensor x, torch::Tensor weight, double eps);"

USE_MINE = False  # the only difference between the "stock" and "mine" modes
CALLS = {"mine": 0, "stock": 0}  # which branch of my_rms_norm ran, counted in both modes
ext = None  # the compiled kernel module, set by build()


def step(name, cmd):
    """Run cmd with output streamed to the log; exit if it fails."""
    print(f"\n=== {name}: {' '.join(cmd)}", flush=True)
    start = time.perf_counter()
    try:
        code = subprocess.run(cmd).returncode
    except OSError:
        traceback.print_exc()
        code = 127
    print(f"=== {name}: exit {code} after {time.perf_counter() - start:.1f}s", flush=True)
    if code != 0:
        sys.exit(f"{name} failed with exit {code}; see the output above")


def build(source):
    """Compile the kernel, or print why it failed and exit."""
    import torch

    try:
        from torch.utils.cpp_extension import is_ninja_available, load_inline

        # load_inline builds with ninja and refuses to start without it.
        if not is_ninja_available():
            print("ninja not found; installing it", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "ninja"], check=True)
            # pip may put the ninja binary in a folder that is not on PATH.
            scripts = [sysconfig.get_path("scripts"), os.path.join(site.getuserbase(), "bin")]
            os.environ["PATH"] = os.pathsep.join(scripts + [os.environ["PATH"]])
        return load_inline(name="rmsnorm_fp16_ext", cpp_sources=DECLARATION,
                           cuda_sources=source, functions=["rmsnorm_fp16"],
                           extra_cuda_cflags=["-O3"], verbose=True)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        print("\n=== load_inline failed; diagnostics follow", flush=True)
        for cmd in ["which nvcc", "nvcc --version"]:
            print(f"\n$ {cmd}", flush=True)
            print(f"(exit {subprocess.run(cmd, shell=True).returncode})", flush=True)
        print(f"\ntorch.version.cuda: {torch.version.cuda} (torch {torch.__version__})", flush=True)
        sys.exit(1)


# ---------------------------------------------------------------- the impl

def supports_args(x, weight, epsilon, variance_size=None):
    """Same rule as vLLM's vllm_c implementation (vllm/kernels/vllm_c.py)."""
    return variance_size is None and (weight is None or weight.dtype == x.dtype)


def kernel_handles(x, weight):
    """What rmsnorm_fp16 itself accepts. Anything else takes the stock path,
    because supports_args admits more than the kernel does."""
    import torch

    return (x.is_cuda and x.dtype == torch.float16 and x.dim() >= 1 and x.is_contiguous()
            and weight is not None and weight.dtype == torch.float16
            and weight.is_contiguous() and weight.numel() == x.shape[-1])


def my_rms_norm(x, weight, epsilon, variance_size=None):
    import torch

    assert variance_size is None
    handled = kernel_handles(x, weight)  # checked in both modes, so the cost matches
    if USE_MINE and handled:
        CALLS["mine"] += 1
        return ext.rmsnorm_fp16(x.view(-1, x.shape[-1]), weight, epsilon).view(x.shape)
    CALLS["stock"] += 1
    output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    torch.ops._C.rms_norm(output, x, weight, epsilon)
    return output


def set_impl_fn(impl, fn):
    try:
        impl.impl_fn = fn
    except Exception:  # e.g. a frozen dataclass
        object.__setattr__(impl, "impl_fn", fn)


class Swap:
    """Installs my_rms_norm by one of two routes and switches between modes.

    priority: registered as MY_IMPL and placed first with ir.ops.rms_norm.set_default
    overwrite: replaces ir.ops.rms_norm.impls["vllm_c"].impl_fn
    """

    def __init__(self, llm, ir):
        self.llm, self.op = llm, ir.ops.rms_norm
        self.route, self.stock_priority = None, self._stock_priority()
        self.vllm_c = self.op.impls["vllm_c"]
        self.vllm_c_fn = self.vllm_c.impl_fn
        print(f"stock rms_norm priority: {self.stock_priority}", flush=True)

    def _stock_priority(self):
        try:
            return list(self.llm.llm_engine.vllm_config.kernel_config.ir_op_priority.rms_norm)
        except Exception:
            traceback.print_exc()
            print("could not read the priority from the config; assuming the logged default",
                  flush=True)
            return ["vllm_c", "native"]

    def install(self):
        global USE_MINE
        USE_MINE = True
        try:
            self.op.register_impl(MY_IMPL, supports_args=supports_args, supported=True)(my_rms_norm)
            self.op.set_default([MY_IMPL, *self.stock_priority])
            self.route = "priority"
            if self._reached():
                return self.route
            print(f"route 'priority': {MY_IMPL} was registered but never called", flush=True)
        except Exception:
            print("route 'priority' was refused:", flush=True)
            traceback.print_exc()
            sys.stderr.flush()
        try:
            self.op.set_default(self.stock_priority)
        except Exception:
            traceback.print_exc()
        set_impl_fn(self.vllm_c, my_rms_norm)
        self.route = "overwrite"
        if self._reached():
            return self.route
        raise RuntimeError("neither route reached my_rms_norm; nothing was swapped")

    def _reached(self):
        """Generate a couple of tokens and check that my_rms_norm ran."""
        from vllm import SamplingParams

        CALLS.update(mine=0, stock=0)
        self.llm.generate(["Hello"], SamplingParams(max_tokens=2, temperature=0.0),
                          use_tqdm=False)
        print(f"route '{self.route}' check: {CALLS}", flush=True)
        return CALLS["mine"] > 0

    def set_mode(self, mode):
        """stock and mine both run my_rms_norm; no_impl removes it."""
        global USE_MINE
        USE_MINE = mode == "mine"
        if self.route == "priority":
            self.op.set_default(self.stock_priority if mode == "no_impl"
                                else [MY_IMPL, *self.stock_priority])
        else:
            set_impl_fn(self.vllm_c, self.vllm_c_fn if mode == "no_impl" else my_rms_norm)


# ---------------------------------------------------------------- steps

def count_calls(llm, ir, prompts):
    """Step 1: wrap every implementation of both ops with a counter."""
    from vllm import SamplingParams

    counts, originals = {}, []
    for op_name in ("rms_norm", "fused_add_rms_norm"):
        for provider, impl in getattr(ir.ops, op_name).impls.items():
            key = (op_name, provider)
            counts[key] = 0
            fn = impl.impl_fn

            def counted(*args, _fn=fn, _key=key, **kwargs):
                counts[_key] += 1
                return _fn(*args, **kwargs)

            originals.append((impl, fn))
            set_impl_fn(impl, counted)
    try:
        params = SamplingParams(max_tokens=MAX_TOKENS, temperature=0.0, ignore_eos=True)
        llm.generate(prompts, params, use_tqdm=False)
    finally:
        for impl, fn in originals:
            set_impl_fn(impl, fn)
    print(f"\nstep 1: calls while generating {MAX_TOKENS} tokens for {len(prompts)} prompts")
    for (op_name, provider), n in counts.items():
        print(f"  {op_name:20s} {provider:12s} {n}")
    sys.stdout.flush()
    return counts


def microbench():
    """Step 4: per-call time of the kernel and torch.ops._C.rms_norm, each in a
    loop of BENCH_CALLS that allocates its output, timed with CUDA events."""
    import torch

    def stock(x, w):
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        torch.ops._C.rms_norm(out, x, w, EPS)
        return out

    def mine(x, w):
        return ext.rmsnorm_fp16(x, w, EPS)

    def loop_us(fn, x, w):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(BENCH_CALLS):
            fn(x, w)
        stop.record()
        stop.synchronize()
        return start.elapsed_time(stop) * 1000.0 / BENCH_CALLS

    torch.manual_seed(0)
    weight = (torch.rand(BENCH_HIDDEN, device=DEVICE) + 0.5).half()
    rows = []
    print(f"\nstep 4: microbenchmark, hidden = {BENCH_HIDDEN}, us per call "
          f"(median of {BENCH_REPEATS} loops of {BENCH_CALLS})")
    for tokens in BENCH_TOKENS:
        x = torch.randn(tokens, BENCH_HIDDEN, device=DEVICE, dtype=torch.float16)
        diff = (mine(x, weight).float() - stock(x, weight).float()).abs().max().item()
        for name, fn in (("stock", stock), ("mine", mine)):
            loop_us(fn, x, weight)  # warm-up
            times = [loop_us(fn, x, weight) for _ in range(BENCH_REPEATS)]
            med = statistics.median(times)
            rows.append({"tokens": tokens, "hidden": BENCH_HIDDEN, "impl": name,
                         "median_us": f"{med:.3f}", "min_us": f"{min(times):.3f}",
                         "max_us": f"{max(times):.3f}",
                         "spread_pct": f"{100 * (max(times) - min(times)) / med:.1f}",
                         "max_abs_diff_vs_stock": f"{diff:.3e}"})
            print(f"  tokens={tokens:5d} {name:5s} median {med:8.3f}  "
                  f"min {min(times):8.3f}  max {max(times):8.3f}  "
                  f"(max |mine - stock| = {diff:.3e})", flush=True)
    return rows


def e2e(llm, swap, prompts):
    """Step 5: one warm-up, then one timed round per entry of ROUNDS."""
    from vllm import SamplingParams

    params = SamplingParams(max_tokens=MAX_TOKENS, temperature=0.0, ignore_eos=True)
    swap.set_mode("stock")
    llm.generate(prompts, params, use_tqdm=False)
    rows, outputs = [], []
    print(f"\nstep 5: {len(prompts)} prompts x {MAX_TOKENS} new tokens per round")
    for i, mode in enumerate(ROUNDS, 1):
        swap.set_mode(mode)
        CALLS.update(mine=0, stock=0)
        start = time.perf_counter()
        results = llm.generate(prompts, params, use_tqdm=False)
        seconds = time.perf_counter() - start
        tokens = sum(len(r.outputs[0].token_ids) for r in results)
        outputs.append([(list(r.outputs[0].token_ids), r.outputs[0].text) for r in results])
        rows.append({"round": i, "mode": mode, "tokens": tokens, "seconds": f"{seconds:.3f}",
                     "tokens_per_s": f"{tokens / seconds:.1f}", "mine_calls": CALLS["mine"],
                     "stock_path_calls": CALLS["stock"]})
        print(f"  round {i} {mode:7s} {tokens / seconds:8.1f} tokens/s   "
              f"kernel calls {CALLS['mine']}, stock-path calls {CALLS['stock']}", flush=True)
    swap.set_mode("stock")
    return rows, outputs


def first_difference(a, b):
    """Index of the first differing token, or None if the sequences are equal."""
    for i, (p, q) in enumerate(zip(a, b)):
        if p != q:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare_text(tokenizer, stock, mine, baseline):
    """Step 6. stock and mine are lists of (token_ids, text) for one round each.
    Positions vs the baseline come from re-tokenizing text, since the baseline
    file stores text only."""
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    rows = []
    for i, ((s_ids, s_text), (m_ids, m_text), b_text) in enumerate(zip(stock, mine, baseline)):
        m_vs_s = first_difference(m_ids, s_ids)
        m_vs_b = None if m_text == b_text else first_difference(encode(m_text), encode(b_text))
        s_vs_b = None if s_text == b_text else first_difference(encode(s_text), encode(b_text))
        rows.append({"prompt_index": i,
                     "mine_vs_stock_identical": m_vs_s is None,
                     "mine_vs_stock_first_diff_token": "" if m_vs_s is None else m_vs_s,
                     "mine_vs_baseline_identical": m_text == b_text,
                     "mine_vs_baseline_first_diff_token": "" if m_vs_b is None else m_vs_b,
                     "stock_vs_baseline_identical": s_text == b_text,
                     "stock_vs_baseline_first_diff_token": "" if s_vs_b is None else s_vs_b})
    return rows


def write_csv(name, rows):
    with open(OUT / name, "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def diffs_line(rows, prefix, show=10):
    """e.g. '61/64 identical; differ at prompt 3 (token 40), prompt 17 (token 102), ...'
    Lists at most `show` prompts; text_compare.csv has them all."""
    differ = [f"prompt {r['prompt_index']} (token {r[prefix + '_first_diff_token']})"
              for r in rows if not r[prefix + "_identical"]]
    line = f"{len(rows) - len(differ)}/{len(rows)} identical"
    if differ:
        line += f"; differ at {', '.join(differ[:show])}"
        if len(differ) > show:
            line += f" and {len(differ) - show} more (see text_compare.csv)"
    return line


def run():
    """Runs in the child process started by main()."""
    global ext
    try:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # before vllm is imported
        os.environ["PATH"] += os.pathsep + "/usr/local/cuda/bin"
        import torch

        gpu = torch.cuda.get_device_name(0)
        print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), {gpu}", flush=True)

        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "clone", "--depth", "1", REPO, tmp], check=True)
            commit = subprocess.run(["git", "-C", tmp, "rev-parse", "HEAD"], check=True,
                                    capture_output=True, text=True).stdout.strip()
            source = (Path(tmp) / "kernels" / "rmsnorm_fp16.cu").read_text()
            baseline = json.loads((Path(tmp) / "results_vllm" / "outputs_baseline.json").read_text())
        prompts = [b["prompt"] for b in baseline]
        print(f"commit {commit}; {len(prompts)} baseline prompts", flush=True)

        ext = build(source)

        import vllm
        from vllm import LLM, ir

        print(f"vllm {vllm.__version__}", flush=True)
        llm = LLM(model=MODEL, dtype="float16", enforce_eager=True, tensor_parallel_size=1)

        counts = count_calls(llm, ir, prompts[:COUNT_PROMPTS])

        swap = Swap(llm, ir)
        route = swap.install()
        print(f"\nstep 2: swapped in by route '{route}'", flush=True)

        bench = microbench()
        rounds, outputs = e2e(llm, swap, prompts)

        by_mode = {m: [i for i, r in enumerate(rounds) if r["mode"] == m] for m in set(ROUNDS)}
        tps = [float(r["tokens_per_s"]) for r in rounds]
        stock_tps = [tps[i] for i in by_mode["stock"]]
        mine_tps = [tps[i] for i in by_mode["mine"]]
        same_stock = all(outputs[i] == outputs[by_mode["stock"][0]] for i in by_mode["stock"])
        same_mine = all(outputs[i] == outputs[by_mode["mine"][0]] for i in by_mode["mine"])
        no_impl_vs_stock = outputs[by_mode["no_impl"][0]] == outputs[by_mode["stock"][0]]
        texts = compare_text(llm.get_tokenizer(), outputs[by_mode["stock"][0]],
                             outputs[by_mode["mine"][0]], [b["text"] for b in baseline])

        write_csv("calls.csv", [{"op": o, "impl": p, "calls": n} for (o, p), n in counts.items()])
        write_csv("microbench.csv", bench)
        write_csv("e2e.csv", rounds)
        write_csv("text_compare.csv", texts)

        med_stock, med_mine = statistics.median(stock_tps), statistics.median(mine_tps)
        summary = [
            f"vllm {vllm.__version__}, torch {torch.__version__} (CUDA {torch.version.cuda}), {gpu}",
            f"repo commit {commit}",
            f"model {MODEL}, float16, enforce_eager=True, VLLM_ENABLE_V1_MULTIPROCESSING=0",
            "",
            f"step 1, calls for {COUNT_PROMPTS} prompts x {MAX_TOKENS} tokens:",
            *(f"  {o} / {p}: {n}" for (o, p), n in counts.items()),
            "",
            f"step 2, swap route: {route}"
            + (f" ({MY_IMPL} first in rms_norm priority)" if route == "priority"
               else " (overwrote ir.ops.rms_norm.impls['vllm_c'].impl_fn)"),
            "",
            f"step 4, microbenchmark at hidden {BENCH_HIDDEN}, us per call, median "
            f"(min-max) of {BENCH_REPEATS} loops of {BENCH_CALLS}:",
            *(f"  tokens {r['tokens']:>5} {r['impl']:5s} {r['median_us']} "
              f"({r['min_us']}-{r['max_us']}), max |mine - stock| {r['max_abs_diff_vs_stock']}"
              for r in bench),
            "",
            f"step 5, end to end, {len(prompts)} prompts x {MAX_TOKENS} tokens, tokens/s:",
            *(f"  round {r['round']} {r['mode']:7s} {r['tokens_per_s']}  (kernel calls "
              f"{r['mine_calls']}, stock-path calls {r['stock_path_calls']})" for r in rounds),
            f"  median stock {med_stock:.1f}, median mine {med_mine:.1f}, "
            f"mine/stock {med_mine / med_stock:.4f}",
            f"  no_impl {tps[by_mode['no_impl'][0]]:.1f} vs median stock {med_stock:.1f}: "
            f"ratio {tps[by_mode['no_impl'][0]] / med_stock:.4f}",
            "",
            "step 6, generated text (first stock round vs first mine round):",
            f"  mine vs stock: {diffs_line(texts, 'mine_vs_stock')}",
            f"  mine vs baseline file: {diffs_line(texts, 'mine_vs_baseline')}",
            f"  stock vs baseline file: {diffs_line(texts, 'stock_vs_baseline')}",
            f"  stock rounds identical to each other: {'yes' if same_stock else 'no'}",
            f"  mine rounds identical to each other: {'yes' if same_mine else 'no'}",
            f"  no_impl round identical to stock: {'yes' if no_impl_vs_stock else 'no'}",
            "  (positions vs the baseline file come from re-tokenizing text)",
        ]
        (OUT / "summary.txt").write_text("\n".join(summary) + "\n")
        print("\n" + "\n".join(summary), flush=True)
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.exit(1)


def main():
    # One GPU, even on a T4 x2 machine.
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    step("install", [sys.executable, "-m", "pip", "install", "vllm"])
    step("nvidia-smi", ["nvidia-smi"])
    step("swap", [sys.executable, os.path.abspath(__file__), "--run"])


if __name__ == "__main__":
    run() if sys.argv[1:] == ["--run"] else main()
