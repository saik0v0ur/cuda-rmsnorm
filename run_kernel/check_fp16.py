"""Kaggle script: build kernels/rmsnorm_fp16.cu with load_inline, check it
against the PyTorch reference, and time both. Uses the torch already on
Kaggle; vllm is not installed.

Clones the repo's default branch for the kernel source (internet must be on)
and writes /kaggle/working/rmsnorm_fp16.csv, one row per size:

  tokens,hidden,path,passed,max_abs_err,mismatches,ours_us,ref_us,speedup,gpu,torch,cuda,commit

path is the kernel the binding should pick: vec8 (hidden % 8 == 0 and 16-byte
aligned) or scalar. Two extra rows exercise the scalar fallback: hidden = 900,
and an input that starts 2 bytes past an aligned address.

Exits 1 if the build fails (after printing nvcc and CUDA diagnostics) or if
any size fails the check (after writing the CSV).
"""
import csv
import os
import site
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import traceback
from pathlib import Path

import torch

REPO = "https://github.com/saik0v0ur/cuda-rmsnorm"
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working"))
DEVICE = "cuda"
HIDDEN = [896, 2048, 4096]  # 896 is Qwen2.5-0.5B's hidden size
TOKENS = [1, 8, 64, 1024]
EPS = 1e-6  # Qwen2.5's rms_norm_eps
ATOL, RTOL = 1e-2, 2e-3
WARMUP, RUNS = 10, 50
FIELDS = ["tokens", "hidden", "path", "passed", "max_abs_err", "mismatches",
          "ours_us", "ref_us", "speedup", "gpu", "torch", "cuda", "commit"]
DECLARATION = "torch::Tensor rmsnorm_fp16(torch::Tensor x, torch::Tensor weight, double eps);"


def reference(x, weight, eps):
    x32 = x.float()
    return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)).to(torch.float16) * weight


def build(source):
    """Compile the kernel, or print why it failed and exit."""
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
        try:
            from torch.utils.cpp_extension import CUDA_HOME
            print(f"CUDA_HOME (as torch sees it): {CUDA_HOME}", flush=True)
        except Exception:
            traceback.print_exc()
        # The last command shows torch's CUDA version for this script's own
        # Python, in case `python` on PATH is a different interpreter.
        for cmd in ["which nvcc", "nvcc --version",
                    'python -c "import torch; print(torch.version.cuda)"',
                    f'"{sys.executable}" -c "import torch; print(torch.version.cuda)"']:
            print(f"\n$ {cmd}", flush=True)
            code = subprocess.run(cmd, shell=True).returncode
            print(f"(exit {code})", flush=True)
        sys.exit(1)


def time_us(fn):
    """Median of RUNS calls, each timed with CUDA events, after WARMUP calls."""
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(RUNS):
        start.record()
        fn()
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop) * 1000.0)
    return statistics.median(times)


def expected_path(x, weight, hidden):
    aligned = x.data_ptr() % 16 == 0 and weight.data_ptr() % 16 == 0
    return "vec8" if hidden % 8 == 0 and aligned else "scalar"


def check(ext, x, weight):
    """Compare against the reference and time both. Returns the CSV fields."""
    tokens, hidden = x.shape
    ours = ext.rmsnorm_fp16(x, weight, EPS)
    ref = reference(x, weight, EPS)
    close = torch.isclose(ours, ref, rtol=RTOL, atol=ATOL)
    err = (ours.float() - ref.float()).abs()
    passed = bool(close.all()) and bool(torch.isfinite(ours).all())
    ours_us = time_us(lambda: ext.rmsnorm_fp16(x, weight, EPS))
    ref_us = time_us(lambda: reference(x, weight, EPS))
    return {"tokens": tokens, "hidden": hidden, "path": expected_path(x, weight, hidden),
            "passed": passed, "max_abs_err": f"{err.max().item():.3e}",
            "mismatches": int((~close).sum().item()), "ours_us": f"{ours_us:.2f}",
            "ref_us": f"{ref_us:.2f}", "speedup": f"{ref_us / ours_us:.2f}"}


def cases():
    """(x, weight) pairs: the requested sweep, then two scalar-fallback cases."""
    for hidden in HIDDEN:
        weight = (torch.rand(hidden, device=DEVICE) + 0.5).half()
        for tokens in TOKENS:
            yield torch.randn(tokens, hidden, device=DEVICE, dtype=torch.float16), weight
    weight = (torch.rand(900, device=DEVICE) + 0.5).half()
    yield torch.randn(64, 900, device=DEVICE, dtype=torch.float16), weight
    # Contiguous, but starts one element (2 bytes) into its buffer.
    buffer = torch.randn(64 * 896 + 1, device=DEVICE, dtype=torch.float16)
    yield buffer[1:].view(64, 896), (torch.rand(896, device=DEVICE) + 0.5).half()


def main():
    # Kaggle images do not always have the CUDA toolkit on PATH.
    os.environ["PATH"] += os.pathsep + "/usr/local/cuda/bin"
    gpu = torch.cuda.get_device_name(0)
    print(f"gpu: {gpu}\ntorch {torch.__version__} (CUDA {torch.version.cuda})", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "clone", "--depth", "1", REPO, tmp], check=True)
        commit = subprocess.run(["git", "-C", tmp, "rev-parse", "HEAD"], check=True,
                                capture_output=True, text=True).stdout.strip()
        source = (Path(tmp) / "kernels" / "rmsnorm_fp16.cu").read_text()
    print(f"commit: {commit}", flush=True)

    ext = build(source)
    torch.manual_seed(0)
    failures = 0
    with open(OUT / "rmsnorm_fp16.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        writer.writeheader()
        for x, weight in cases():
            row = {**check(ext, x, weight), "gpu": gpu, "torch": torch.__version__,
                   "cuda": torch.version.cuda, "commit": commit}
            writer.writerow(row)
            f.flush()
            failures += not row["passed"]
            print(",".join(str(row[k]) for k in FIELDS[:9]), flush=True)

    print(f"\nwrote {OUT / 'rmsnorm_fp16.csv'}: {failures} failed", flush=True)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
