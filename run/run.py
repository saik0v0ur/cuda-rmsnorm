"""Kaggle script: build and benchmark every kernel in the cuda-rmsnorm repo.

Clones the repo's default branch, compiles each kernels/*.cu, runs the sweep and
writes results.csv to the working directory. Every kernel gets one row per
configuration whatever happens; the status column says how it went:

  ok              ran and passed the correctness check
  check_failed    ran, but max relative error was above the harness tolerance
  compile_failed  nvcc failed, so nothing was run
  run_failed      crashed, timed out, hit a CUDA error or printed bad output

Benchmark failures do not fail the script. Setup failures (clone, no kernels) do.
"""
import csv
import os
import subprocess
import tempfile
from pathlib import Path

REPO = "https://github.com/saik0v0ur/cuda-rmsnorm"
HIDDEN = [512, 2048, 4096, 8192]
ROWS = [1, 64, 1024]
COMPILE_TIMEOUT_S = 600
RUN_TIMEOUT_S = 300
FIELDS = ["kernel", "rows", "hidden", "median_us", "max_rel_err",
          "status", "detail", "gpu", "commit"]


def run(cmd, timeout):
    """Return (exit code, stdout, stderr); the code is None if it never finished."""
    try:
        p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True,
                           errors="replace", timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return None, "", f"timed out after {timeout}s"
    except OSError as e:
        return None, "", str(e)


def summarize(code, text):
    """Put a failure on one line for the CSV. The log has the full text."""
    return f"exit {code}: {' '.join(text.split())}"[:500]


def gpu_name():
    code, out, err = run(["nvidia-smi", "-i", "0", "--query-gpu=name",
                          "--format=csv,noheader"], 60)
    if code == 0 and out.strip():
        return out.strip()
    print(f"nvidia-smi failed: {out}{err}", flush=True)
    return "unknown"


def compile_kernel(source, binary):
    """Return an empty string on success, otherwise the failure detail."""
    code, out, err = run(["nvcc", "-O3", "-std=c++17", "-o", binary, source],
                         COMPILE_TIMEOUT_S)
    if out or err:
        print(out + err, flush=True)
    return "" if code == 0 else summarize(code, err or out)


def bench(binary, rows, hidden):
    code, out, err = run([binary, rows, hidden], RUN_TIMEOUT_S)
    if err:
        print(err, flush=True)
    result = {"status": "run_failed", "detail": summarize(code, err or out)}
    # The harness prints kernel,rows,hidden,median_us,max_rel_err and exits
    # 0 (passed) or 1 (error above tolerance). Anything else is a failed run.
    fields = out.strip().split(",")
    if code in (0, 1) and len(fields) == 5 and fields[1:3] == [str(rows), str(hidden)]:
        result["median_us"], result["max_rel_err"] = fields[3:]
        if code == 0:
            result.update(status="ok", detail="")
        else:
            result["status"] = "check_failed"
    return result


def main():
    # Make CUDA device 0 the same GPU as nvidia-smi index 0.
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    # Kaggle images do not always have the CUDA toolkit on PATH.
    os.environ["PATH"] += os.pathsep + "/usr/local/cuda/bin"

    # Work in a temp dir so only results.csv ends up in the Kaggle output.
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "repo"
        subprocess.run(["git", "clone", "--depth", "1", REPO, str(repo)], check=True)
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
                                capture_output=True, text=True).stdout.strip()
        gpu = gpu_name()
        print(f"gpu: {gpu}\ncommit: {commit}", flush=True)

        sources = sorted((repo / "kernels").glob("*.cu"))
        if not sources:
            raise SystemExit("no kernels/*.cu files in the repo")

        counts = {}
        with open("results.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, FIELDS, restval="", lineterminator="\n")
            writer.writeheader()
            for source in sources:
                print(f"== {source.name}", flush=True)
                binary = Path(tmp) / source.stem
                compile_error = compile_kernel(source, binary)
                for hidden in HIDDEN:
                    for rows in ROWS:
                        if compile_error:
                            result = {"status": "compile_failed", "detail": compile_error}
                        else:
                            result = bench(binary, rows, hidden)
                        row = {"kernel": source.stem, "rows": rows, "hidden": hidden,
                               "gpu": gpu, "commit": commit, **result}
                        writer.writerow(row)
                        f.flush()  # keep finished rows if the session is killed
                        counts[row["status"]] = counts.get(row["status"], 0) + 1
                        print(*(row.get(k, "") for k in FIELDS[:6]), sep=",", flush=True)

    print(f"wrote results.csv: {counts}", flush=True)


if __name__ == "__main__":
    main()
