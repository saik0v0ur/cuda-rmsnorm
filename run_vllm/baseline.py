"""Kaggle script: vLLM baseline for Qwen2.5-0.5B-Instruct on one T4, before
any RMSNorm kernel changes.

Writes to /kaggle/working:
  rmsnorm_source.txt     installed vllm files that define RMSNorm, the rms_norm
                         and fused_add_rms_norm ops, and their dispatch: the
                         matching lines, then the first 200 lines of each file
  summary.txt            tokens per second for 3 timed rounds, and the median
  outputs_baseline.json  generated text for all 64 prompts

Model work runs in a fresh Python process, so it imports the torch that pip
just installed. Any failure prints its full output or traceback and exits
nonzero, so Kaggle marks the run as an error.
"""
import json
import os
import re
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working"))
ROUNDS = 3
MAX_TOKENS = 128
HEAD_LINES = 200

TOPICS = [
    "volcanoes", "the printing press", "honeybees", "black holes", "the Roman Empire",
    "photosynthesis", "jazz", "the immune system", "glaciers", "chess openings",
    "the Silk Road", "electric cars", "coral reefs", "the French Revolution", "vaccines",
    "the moon landing", "rainforests", "compilers", "the stock market", "octopuses",
    "solar panels", "the Renaissance", "earthquakes", "coffee", "the internet",
    "dinosaurs", "climate change", "origami", "the human heart", "submarines",
    "ancient Egypt", "GPUs", "migratory birds", "the periodic table", "bread baking",
    "hurricanes", "the violin", "plate tectonics", "antibiotics", "the Great Wall",
    "quantum computers", "tea ceremonies", "the water cycle", "lighthouses", "neurons",
    "the Olympic Games", "deserts", "bicycles", "the speed of light", "mushrooms",
    "railways", "the ozone layer", "sign language", "telescopes", "wolves",
    "cryptography", "the Amazon River", "paper money", "tides", "robots",
    "the Industrial Revolution", "penguins", "satellites", "sourdough",
]
PROMPTS = [f"Write a short paragraph about {t}." for t in TOPICS]
assert len(PROMPTS) == 64

# What marks a file as part of RMSNorm or its dispatch, checked line by line.
LINE_PATTERNS = {
    "defines class RMSNorm": re.compile(r"^class RMSNorm\b"),
    # Broad on purpose: implementations may be named like rms_norm_vllm_c.
    "defines an rms_norm function": re.compile(r"^\s*def \w*rms_norm\w*\("),
    "names the op as a string": re.compile(r"[\"'](fused_add_)?rms_norm[\"']"),
    "calls a compiled rms_norm op": re.compile(r"torch\.ops\.\w+\.\w*rms_norm\w*"),
    "defines the op priority config": re.compile(r"^class IrOpPriorityConfig\b"),
    # "vllm_c" is the top-priority implementation name in vllm 0.35's log.
    "names the vllm_c implementation": re.compile(r"[\"']vllm_c[\"']"),
}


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


def dump_rmsnorm_source(vllm_dir, version):
    """Write every matching .py file under vllm_dir to rmsnorm_source.txt."""
    found = []
    for path in sorted(vllm_dir.rglob("*.py")):
        lines = path.read_text(errors="replace").splitlines()
        rel = path.relative_to(vllm_dir.parent).as_posix()
        reasons, hits = set(), []
        for number, line in enumerate(lines, 1):
            matched = [r for r, p in LINE_PATTERNS.items() if p.search(line)]
            if matched:
                reasons.update(matched)
                hits.append(f"  {number:5d}: {line.strip()[:160]}")
        # The Transformers backend swaps each Hugging Face norm for vLLM's RMSNorm.
        if "/transformers/" in rel and any("RMSNorm" in l for l in lines):
            reasons.add("Transformers backend file that uses RMSNorm")
        if reasons:
            found.append((rel, lines, sorted(reasons), hits))

    with open(OUT / "rmsnorm_source.txt", "w") as f:
        f.write(f"vllm {version}, installed at {vllm_dir}\n{len(found)} matching files:\n")
        f.writelines(f"  {rel}\n" for rel, *_ in found)
        for rel, lines, reasons, hits in found:
            f.write(f"\n{'=' * 100}\n{rel} ({len(lines)} lines)\n")
            f.write(f"matched: {'; '.join(reasons)}\n")
            if hits:
                f.write("matching lines:\n" + "\n".join(hits) + "\n")
            f.write(f"--- first {min(HEAD_LINES, len(lines))} lines\n")
            f.write("\n".join(lines[:HEAD_LINES]) + "\n")
    print(f"\nwrote rmsnorm_source.txt: {len(found)} files", flush=True)
    for rel, _, reasons, _ in found:
        print(f"  {rel}: {'; '.join(reasons)}", flush=True)


def profile_warmup(llm, params):
    """Warm-up generation under the profiler, printing which norm kernels ran
    and their share of GPU time. Diagnostic only: any failure is logged and
    the warm-up runs again without the profiler."""
    try:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            llm.generate(PROMPTS, params)
        events = prof.key_averages()

        def gpu_us(e):
            return getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0)

        total = sum(gpu_us(e) for e in events)
        norms = sorted((e for e in events if "norm" in e.key.lower()), key=gpu_us, reverse=True)
        print(f"\nwarm-up GPU kernel time: {total / 1e3:.1f} ms; kernels with 'norm' in the name:")
        for e in norms:
            print(f"  {gpu_us(e) / 1e3:9.2f} ms  {e.count:7d} calls  {e.key[:140]}")
        if total:
            print(f"  norm share of GPU time: {100 * sum(gpu_us(e) for e in norms) / total:.2f}%")
        sys.stdout.flush()
    except Exception:
        print("\nprofiling the warm-up failed; warming up without it:", flush=True)
        traceback.print_exc()
        sys.stderr.flush()
        llm.generate(PROMPTS, params)


def baseline():
    """Runs in the child process started by main()."""
    try:
        # Keeps the engine in this process. Must be set before vllm is imported.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        import torch
        import vllm
        from vllm import LLM, SamplingParams

        print(f"vllm {vllm.__version__}")
        print(f"torch {torch.__version__} (CUDA {torch.version.cuda})")
        gpu = torch.cuda.get_device_name(0)
        print(f"device: {gpu}", flush=True)

        dump_rmsnorm_source(Path(vllm.__file__).parent, vllm.__version__)

        start = time.perf_counter()
        llm = LLM(model=MODEL, dtype="float16", enforce_eager=True, tensor_parallel_size=1)
        print(f"\nload: {time.perf_counter() - start:.1f}s", flush=True)

        # Greedy, and ignore end-of-text so every prompt generates MAX_TOKENS.
        params = SamplingParams(max_tokens=MAX_TOKENS, temperature=0.0, ignore_eos=True)
        profile_warmup(llm, params)

        rates, texts = [], []
        for r in range(1, ROUNDS + 1):
            start = time.perf_counter()
            results = llm.generate(PROMPTS, params)
            seconds = time.perf_counter() - start
            tokens = sum(len(res.outputs[0].token_ids) for res in results)
            rates.append(tokens / seconds)
            texts.append([res.outputs[0].text for res in results])
            print(f"round {r}: {tokens} tokens in {seconds:.2f}s = {rates[-1]:.1f} tokens/s",
                  flush=True)
        median = statistics.median(rates)
        same = all(t == texts[0] for t in texts)

        summary = [
            f"model: {MODEL} (float16, enforce_eager=True, VLLM_ENABLE_V1_MULTIPROCESSING=0)",
            f"vllm {vllm.__version__}, torch {torch.__version__}, {gpu}",
            f"workload: {len(PROMPTS)} prompts x {MAX_TOKENS} new tokens, temperature 0, "
            f"ignore_eos, one warm-up generation before timing",
            *(f"round {i}: {rate:.1f} tokens/s" for i, rate in enumerate(rates, 1)),
            f"median: {median:.1f} tokens/s",
            f"text identical across timed rounds: {'yes' if same else 'no'}",
        ]
        (OUT / "summary.txt").write_text("\n".join(summary) + "\n")
        print("\n" + "\n".join(summary), flush=True)

        # Text from the last timed round.
        outputs = [{"prompt": p, "text": t} for p, t in zip(PROMPTS, texts[-1])]
        (OUT / "outputs_baseline.json").write_text(json.dumps(outputs, indent=2) + "\n")
        print(f"\nwrote summary.txt and outputs_baseline.json to {OUT}", flush=True)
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
    step("baseline", [sys.executable, os.path.abspath(__file__), "--baseline"])


if __name__ == "__main__":
    baseline() if sys.argv[1:] == ["--baseline"] else main()
