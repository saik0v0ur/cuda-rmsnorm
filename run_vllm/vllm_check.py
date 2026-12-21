"""Kaggle script: check that vLLM installs and generates text on the GPU.

Installs vllm, prints versions and nvidia-smi, loads Qwen2.5-0.5B-Instruct in
float16 with enforce_eager=True on one GPU, and times 64 generated tokens.

Generation runs in a fresh Python process, so it imports the torch that pip
just installed rather than one already loaded. Any failure prints its full
output or traceback and exits nonzero, so Kaggle marks the run as an error.
"""
import os
import subprocess
import sys
import time
import traceback

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT = "Explain what RMSNorm does in a neural network, in two sentences."
MAX_TOKENS = 64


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


def generate():
    """Runs in the child process started by main()."""
    try:
        import torch
        import vllm
        from vllm import LLM, SamplingParams

        print(f"vllm {vllm.__version__}")
        print(f"torch {torch.__version__} (CUDA {torch.version.cuda})")
        print(f"device: {torch.cuda.get_device_name(0)}", flush=True)

        start = time.perf_counter()
        llm = LLM(model=MODEL, dtype="float16", enforce_eager=True, tensor_parallel_size=1)
        print(f"\nload: {time.perf_counter() - start:.1f}s", flush=True)

        # Greedy, and ignore end-of-text so exactly MAX_TOKENS are generated.
        params = SamplingParams(max_tokens=MAX_TOKENS, temperature=0.0, ignore_eos=True)
        start = time.perf_counter()
        out = llm.generate([PROMPT], params)[0].outputs[0]
        seconds = time.perf_counter() - start

        print(f"\nprompt: {PROMPT}\noutput: {out.text}")
        print(f"\ngenerated {len(out.token_ids)} tokens in {seconds:.2f}s "
              f"({len(out.token_ids) / seconds:.1f} tokens/s)", flush=True)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.exit(1)


def main():
    # One GPU, even on a T4 x2 machine.
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    step("install", [sys.executable, "-m", "pip", "install", "vllm"])
    step("nvidia-smi", ["nvidia-smi"])
    step("generate", [sys.executable, os.path.abspath(__file__), "--generate"])


if __name__ == "__main__":
    generate() if sys.argv[1:] == ["--generate"] else main()
