"""Fill agent/evaluate_template.py with test candidates, push it to Kaggle, and
check the results against EXPECTED.

fill() always adds the seed (0) and seed_copy, the control (1). This adds:
  2. infinite_loop  every thread of both kernels spins forever: expect timeout,
                    then a GPU that still works
  3. wrong_formula  forgets to divide the sum of squares by hidden: expect
                    wrong_output. It runs after the hang, so it also shows the
                    run carried on with a usable GPU.

Writes agent/_build/evaluate.py and agent/_build/kernel-metadata.json
(slug cuda-rmsnorm-agent-eval, GPU on, internet off).

  python agent/push_test.py              fill, push, wait, download, check
  python agent/push_test.py --no-push    fill and check the script parses; no GPU needed
  python agent/push_test.py --no-wait    fill and push only
  python agent/push_test.py --check DIR  only check DIR/results.json against EXPECTED

Exits non-zero if any candidate's result disagrees with EXPECTED.
"""
import argparse
import ast
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

AGENT = Path(__file__).resolve().parent
ROOT = AGENT.parent
BUILD = AGENT / "_build"
SEED = ROOT / "kernels" / "rmsnorm_fp16.cu"
DOWNLOAD = ROOT / "results_agent_test"
SLUG = "supersmartforce/cuda-rmsnorm-agent-eval"
EXPECTED = {
    "seed": "ok",
    "seed_copy": "ok",
    "wrong_formula": "wrong_output",
    "infinite_loop": "timeout",
}
POLL_S, MAX_WAIT_S = 30, 90 * 60
METADATA = {
    "id": SLUG,
    "title": "cuda-rmsnorm-agent-eval",
    "code_file": "evaluate.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": True,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": [],
}

sys.dont_write_bytecode = True  # keep agent/__pycache__ out of the repo
sys.path.insert(0, str(AGENT))
import evaluate_template  # noqa: E402

HANG = '  if (hidden > 0) { for (;;) { __nanosleep(1000); } }\n'


def replace_all(text, old, new, expected):
    """str.replace that insists on exactly `expected` occurrences, so a change
    to the seed cannot silently leave a test candidate identical to it."""
    found = text.count(old)
    if found != expected:
        sys.exit(f"expected {expected} occurrences of {old!r} in {SEED.name}, found {found}")
    return text.replace(old, new)


def test_candidates(seed):
    # Both kernels (vec8 and scalar) get each change, so every size is affected.
    # The kernel signatures both end in this line; the loop goes first in the body.
    # __nanosleep is a side effect, so the compiler must keep the loop (sm_70+; T4 is sm_75).
    hang = replace_all(seed, "int hidden, float eps) {\n", "int hidden, float eps) {\n" + HANG, 2)
    wrong = replace_all(seed, "block_sum(sum) / hidden + eps", "block_sum(sum) + eps", 2)
    return [{"name": "infinite_loop", "source": hang},
            {"name": "wrong_formula", "source": wrong}]


def check_filled(script, expected):
    """The filled script parses, compiles, and embeds exactly `expected`."""
    tree = ast.parse(script, filename="evaluate.py")
    compile(tree, "evaluate.py", "exec")
    embedded = None
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and getattr(node.targets[0], "id", None) == "CANDIDATES_JSON"):
            embedded = json.loads(ast.literal_eval(node.value))
    if embedded != expected:
        sys.exit("the filled script does not embed the expected candidates")


def build():
    seed = SEED.read_text()
    candidates = test_candidates(seed)
    script = evaluate_template.fill(candidates, seed)
    expected = [{"name": "seed", "source": seed}, {"name": "seed_copy", "source": seed}] + candidates
    check_filled(script, expected)
    if sorted(c["name"] for c in expected) != sorted(EXPECTED):
        sys.exit("EXPECTED does not name exactly the candidates in the script")

    metadata = json.dumps(METADATA, indent=2) + "\n"
    found = evaluate_template.find_secrets(script + metadata)
    if found:
        sys.exit(f"refusing to write: output matches credential patterns {found}")
    if BUILD.exists():
        shutil.rmtree(BUILD)
    BUILD.mkdir()
    (BUILD / "evaluate.py").write_text(script)
    (BUILD / "kernel-metadata.json").write_text(metadata)
    print(f"wrote {BUILD / 'evaluate.py'} ({len(script)} bytes, {len(expected)} candidates: "
          + ", ".join(c["name"] for c in expected) + ")")
    print("the filled script parses and embeds the expected candidates")


def kaggle(*args, capture=False):
    cmd = ["kaggle", *args]
    print("$ " + " ".join(cmd), flush=True)
    try:
        return subprocess.run(cmd, capture_output=capture, text=True)
    except FileNotFoundError:
        sys.exit("kaggle CLI not found; pip install kaggle")


def wait_for_run():
    """Poll until the pushed version finishes. Right after a push the status
    can still be the previous version's, so a finished state only counts once
    a queued/running state has been seen, or after a few polls."""
    seen_active, polls, start = False, 0, time.time()
    while time.time() - start < MAX_WAIT_S:
        time.sleep(POLL_S)
        polls += 1
        p = kaggle("kernels", "status", SLUG, capture=True)
        text = (p.stdout + p.stderr).lower()
        state = next((s for s in ("queued", "running", "complete", "error", "cancel")
                      if s in text), "unknown")
        print(f"  {int(time.time() - start)} s: {state}", flush=True)
        if state in ("queued", "running"):
            seen_active = True
        elif state in ("complete", "error", "cancel") and (seen_active or polls >= 6):
            return state
    sys.exit(f"gave up waiting after {MAX_WAIT_S} s")


def check_results(folder):
    """Compare folder/results.json with EXPECTED. Returns the number of problems."""
    path = Path(folder) / "results.json"
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        print(f"cannot read {path}: {exc}")
        return 1
    by_name = {c["name"]: c for c in data.get("candidates", [])}
    problems = []
    for name, want in EXPECTED.items():
        got = by_name.get(name, {}).get("status", "missing")
        print(f"  {name:14s} expected {want:13s} got {got}")
        if got != want:
            problems.append(f"{name}: expected {want}, got {got}")
    hang = by_name.get("infinite_loop", {})
    if hang.get("status") == "timeout" and hang.get("gpu_ok_after") is not True:
        problems.append("infinite_loop: the GPU probe after the timeout did not pass")
    order = [c["name"] for c in data.get("candidates", [])]
    if "infinite_loop" in order and order.index("infinite_loop") == len(order) - 1:
        problems.append("infinite_loop ran last, so nothing shows the run carried on")
    control = by_name.get("seed_copy", {}).get("score")
    if control:
        print(f"  control geomean {control['geomean_speedup']} "
              f"(range {control['speedup_min']}-{control['speedup_max']}, "
              f"max pair spread {control['max_pair_spread_pct']}%)")
    for p in problems:
        print("DISAGREES: " + p)
    print("all candidates match EXPECTED" if not problems else f"{len(problems)} problem(s)")
    return len(problems)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-push", action="store_true",
                        help="only fill and check that the script parses")
    parser.add_argument("--no-wait", action="store_true", help="push, then stop")
    parser.add_argument("--check", metavar="DIR", help="only check DIR/results.json")
    args = parser.parse_args()

    if args.check:
        return 1 if check_results(args.check) else 0
    build()
    if args.no_push:
        return 0
    if kaggle("kernels", "push", "-p", str(BUILD)).returncode != 0:
        return 1
    if args.no_wait:
        return 0
    state = wait_for_run()
    print(f"run finished: {state}")
    DOWNLOAD.mkdir(exist_ok=True)
    if kaggle("kernels", "output", SLUG, "-p", str(DOWNLOAD), "--force").returncode != 0:
        return 1
    return 1 if check_results(DOWNLOAD) else 0


if __name__ == "__main__":
    sys.exit(main())
