"""Fill agent/evaluate_template.py with three test candidates and push it to Kaggle.

The candidates, after the seed that fill() always puts first as candidate 0:
  1. seed_copy      kernels/rmsnorm_fp16.cu unchanged: expect ok, speedup ~1.0x
                    (the spread around 1.0 shows the measurement noise)
  2. wrong_formula  forgets to divide the sum of squares by hidden: expect wrong_output
  3. infinite_loop  every thread spins forever: expect timeout, and the run carries on

Writes agent/_build/evaluate.py and agent/_build/kernel-metadata.json
(slug cuda-rmsnorm-agent-eval, GPU on, internet off), then runs
`kaggle kernels push -p agent/_build/`.

  python agent/push_test.py            fill, check, push
  python agent/push_test.py --no-push  fill and check that the script parses; no GPU needed

Fetch the results with:
  kaggle kernels output supersmartforce/cuda-rmsnorm-agent-eval -p results_agent_eval
"""
import argparse
import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path

AGENT = Path(__file__).resolve().parent
ROOT = AGENT.parent
BUILD = AGENT / "_build"
SEED = ROOT / "kernels" / "rmsnorm_fp16.cu"
METADATA = {
    "id": "supersmartforce/cuda-rmsnorm-agent-eval",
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


def replace_all(text, old, new, expected):
    """str.replace that insists on exactly `expected` occurrences, so a change
    to the seed cannot silently leave a test candidate identical to it."""
    found = text.count(old)
    if found != expected:
        sys.exit(f"expected {expected} occurrences of {old!r} in {SEED.name}, found {found}")
    return text.replace(old, new)


def test_candidates(seed):
    # Both kernels (vec8 and scalar) get each change, so every size is affected.
    wrong = replace_all(seed, "block_sum(sum) / hidden + eps", "block_sum(sum) + eps", 2)
    # volatile, so the compiler cannot prove the loop endless and drop it.
    hang = replace_all(seed, "  float sum = 0.0f;\n",
                       "  volatile int spin = 1;\n  while (spin) {}\n  float sum = 0.0f;\n", 2)
    return [{"name": "seed_copy", "source": seed},
            {"name": "wrong_formula", "source": wrong},
            {"name": "infinite_loop", "source": hang}]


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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-push", action="store_true",
                        help="only fill and check that the script parses")
    args = parser.parse_args()

    seed = SEED.read_text()
    candidates = test_candidates(seed)
    script = evaluate_template.fill(candidates, seed)
    expected = [{"name": "seed", "source": seed}] + candidates
    check_filled(script, expected)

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

    if args.no_push:
        return 0
    cmd = ["kaggle", "kernels", "push", "-p", str(BUILD)]
    print("$ " + " ".join(cmd), flush=True)
    try:
        return subprocess.run(cmd).returncode
    except FileNotFoundError:
        sys.exit("kaggle CLI not found; pip install kaggle")


if __name__ == "__main__":
    sys.exit(main())
