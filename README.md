# cuda-rmsnorm

This is my project where I write RMSNorm as CUDA kernels and time them on a free Tesla T4 from Kaggle.

RMSNorm takes each row, figures out how big its numbers are on average, and scales the row by that: `y = x * rsqrt(mean(x^2) + eps) * weight`. The input is float32 with shape (rows, hidden).

## What's in here

- `kernels/harness.cuh`: does the timing and checks the answers
- `kernels/rmsnorm_v1.cu`: one thread per row
- `kernels/rmsnorm_v2.cu`: one block of 256 threads per row
- `kernels/rmsnorm_v3.cu`: v2 plus `float4` loads and warp shuffles
- `run/run.py`: compiles every kernel, tries all the sizes, writes `results.csv`
- `run/kernel-metadata.json`: settings for the Kaggle job

## How I measured

I time each size with CUDA events after a warmup, run it 50 times and take the median. The output gets compared to a double precision version on the CPU. If the max relative error is over 1e-5, the run counts as a fail.

To run it:

```
kaggle kernels push -p run/
kaggle kernels status supersmartforce/cuda-rmsnorm
kaggle kernels output supersmartforce/cuda-rmsnorm -p results/
```

## v1 results

Times are in microseconds. All 12 sizes passed (commit `e18ad22`).

| rows \ hidden | 512 | 2048 | 4096 | 8192 |
|---|---|---|---|---|
| 1 | 47.1 | 106.5 | 139.1 | 268.1 |
| 64 | 165.9 | 560.5 | 740.3 | 1423.4 |
| 1024 | 509.4 | 2498.7 | 2692.3 | 5234.7 |

Something I can't explain yet: at 1024 rows, going from hidden = 2048 to 4096 only added about 8% more time. When I ran v1 again, the 2048 time changed a lot, so some of this might just be noise.

## v2 predictions

I made these before running v2. I cleaned up the wording later, and the original is in the git history. These are guesses, since I haven't checked them with a profiler.

**Why I thought v2 would be faster.** Every row gets its own block of 256 threads, so 1024 rows means 1024 blocks spread across all 40 processors instead of only 4. Each thread only has to handle hidden/256 numbers. Threads next to each other also read memory next to each other, so one memory request can cover a whole group of 32 threads.

**How the sums get combined.** I used a tree reduction in shared memory. Each thread writes down its partial sum, then they get added in pairs for 8 rounds (256 → 128 → … → 1), with a barrier between rounds so nobody reads a number before it's written. One thread works out the scale and then all 256 use it to write the output.

**Where I thought it would help the least.** My guess was rows = 1, hidden = 512. There's only one block, so 39 of the 40 processors aren't doing anything. Each thread only adds 2 numbers, so most of the time goes to the 8 combining rounds and just launching the kernel.

## v2 results

All 12 sizes passed (commit `9242052`).

| rows \ hidden | 512 | 2048 | 4096 | 8192 |
|---|---|---|---|---|
| 1 | 9.5 | 8.2 | 8.2 | 10.7 |
| 64 | 8.4 | 8.2 | 10.6 | 16.2 |
| 1024 | 29.2 | 77.8 | 184.3 | 427.0 |

Compared to v1 from the same run, the biggest size (1024 × 8192) got about 12x faster. The smallest gain was about 4x at rows = 1, hidden = 512, which is what I guessed.

## v3 predictions

I wrote these before running v3.

**Where I think v3 will help the most.** Probably small hidden with lots of rows, like 1024 × 512. Combining the sums costs about the same for every row, so it takes up most of the time when each thread barely has anything to add. At 1024 × 8192 the most it can gain is about 1.35x, because v2 is already at about 74% of the memory bandwidth (1 / 0.74). With only 1 row, the launch cost hides most of any improvement.

**What happens at hidden = 512.** There are only 128 `float4`s, so threads 0 to 127 each load one and threads 128 to 255 (4 of the 8 warps) get nothing. The answer should still be right as long as those threads add zero. Half the block isn't doing anything useful, but it still takes up thread slots and waits at the barriers, so a 128 thread block would probably fit this size better.

## v3 results

All 12 sizes passed (commit `8ef7597`).

| rows \ hidden | 512 | 2048 | 4096 | 8192 |
|---|---|---|---|---|
| 1 | 7.1 | 6.6 | 6.6 | 8.2 |
| 64 | 7.6 | 8.0 | 8.4 | 12.7 |
| 1024 | 16.5 | 73.7 | 173.2 | 411.6 |

Here's v3 next to v2 at 1024 rows, both from the same run:

| hidden | v2 | v3 | how much faster |
|---|---|---|---|
| 512 | 29.8 | 16.5 | 1.80x |
| 2048 | 77.8 | 73.7 | 1.06x |
| 4096 | 184.0 | 173.2 | 1.06x |
| 8192 | 428.0 | 411.6 | 1.04x |

I guessed 1024 × 512 would get the biggest boost, and it did. At 1024 × 8192, v3 is about 12.7x faster than v1 from the same run.

The times for 1 and 64 rows are so small (under 15 µs) that I wouldn't read much into the differences between them. I haven't tested my idea about using a 128 thread block at hidden = 512.

## Where my math was off

My v3 prediction used the idea that v2 was already at 74% of the memory bandwidth. That number probably isn't right. It counted `x` as being read from GPU memory twice, but the second read is likely coming from cache. If I count it the old way, v3 at 1024 × 512 would be going faster than the T4's peak of 320 GB/s, which can't be real memory traffic.

Counting one read and one write, the biggest size is closer to 50% of peak. I don't know yet what's holding it back, and I'd need a profiler like Nsight Compute to check.
## vLLM predictions

I'm planning to swap my RMSNorm into vLLM (Qwen2.5-0.5B, float16, on the Kaggle T4) and compare tokens per second with and without it. This is what I think will happen, written before I run any of it.

**What I expect.** Almost no change. It'll probably be within run-to-run noise, and it could even be slightly slower. RMSNorm is a tiny share of the time per token, so even an infinitely fast kernel can't move the total much (Amdahl's law).

**Why it could be slower.** I guessed vLLM's own RMSNorm also does the residual add in the same kernel, so a version that doesn't would need an extra pass over memory. Wrapping my kernel in Python adds a little overhead too.

*Added after reading vLLM's source, still before any swap results:* the residual-add guess might not apply here. This run goes through vLLM's Transformers backend, which probably only calls the plain `rms_norm` op and never the fused add version. I hadn't counted the calls yet when I wrote this, so it was a hypothesis. I counted them in the swap run and it turned out to be right (see the vLLM results below).

**What counts as noise.** A change smaller than the spread across the 3 timed rounds doesn't count as a real difference.

**Second test.** Since the full model will probably hide any difference, I'll also time vLLM's RMSNorm against mine on its own at hidden = 896 (this model's width) in float16.

## vLLM baseline (stock kernel, before any swap)

Setup: Qwen/Qwen2.5-0.5B-Instruct in float16 on a Kaggle Tesla T4, vLLM 0.35.0, torch 2.14.0+cu130, `enforce_eager=True`. The workload is 64 prompts with 128 new tokens each, temperature 0, one warm-up generation before timing.

| round | tokens/s |
|---|---|
| 1 | 1476.1 |
| 2 | 1477.3 |
| 3 | 1478.2 |

The median is 1477.3 tokens/s. The three rounds differ by about 2 tokens/s (roughly 0.14%). That turned out to be too optimistic as a noise floor: in the swap run, the stock rounds alone ranged from 1456.6 to 1500.9 (about 3%). The generated text was identical across all three rounds, and I saved it to `results_vllm/outputs_baseline.json` so I can diff it against the swapped version later.

One caveat: different Kaggle runs can land on different machines, so I'll compare stock and swapped inside the same run instead of against this number.

## vLLM results

I wrote a float16 version of v3 (8 halves per load, 128 threads per block, float32 sums) and checked it against vLLM's own tolerance (atol 1e-2, rtol 2e-3). It passed on every size I tried, including a plain fallback path for widths that aren't divisible by 8. Then I plugged it into vLLM 0.35's `rms_norm` op and ran Qwen2.5-0.5B on the T4. Everything below came from one Kaggle run, with stock and mine alternating inside it.

**Which ops actually run.** I counted calls for 4 prompts x 128 tokens. `rms_norm` ran 6272 times and `fused_add_rms_norm` ran 0 times. 6272 is exactly 128 steps x 49 calls (2 per layer x 24 layers, plus the final norm). So my guess about the residual add being fused into the same kernel was wrong for this setup. The model goes through vLLM's Transformers backend, which does the residual add itself.

**Microbenchmark at hidden = 896** (microseconds per call, median of 10 loops of 200 calls):

| tokens | stock | mine |
|---|---|---|
| 1 | 17.5 | 11.3 |
| 8 | 17.7 | 11.4 |
| 64 | 18.1 | 11.9 |
| 1024 | 18.4 | 16.5 |

Mine is lower at every size. I don't know how much of that is the kernel and how much is call overhead. A T4 shouldn't need 11 microseconds to touch 896 numbers, so I think most of the gap at small sizes is launch and dispatch cost (my C++ wrapper against going through `torch.ops`). I can't separate them without a profiler, so that's a guess. The gap at 1024 tokens is more likely to be real, since the spread there is tiny.

**End to end** (64 prompts x 128 new tokens, tokens/s):

| round | mode | tokens/s |
|---|---|---|
| 1 | stock | 1500.9 |
| 2 | mine | 1469.9 |
| 3 | stock | 1456.6 |
| 4 | mine | 1466.0 |
| 5 | stock | 1456.6 |
| 6 | mine | 1499.0 |
| 7 | no swap at all | 1499.4 |

The medians are 1456.6 for stock and 1469.9 for mine, a ratio of 1.009. The stock rounds alone spread by about 3%, so by my own noise rule this is no measurable difference. That matches what I predicted. It also matches a rough estimate: saving about 6 microseconds on 49 calls is about 0.3 ms per step, against roughly 43 ms per step, so under 1% at best.

**The text isn't identical.** 51 of the 64 outputs match stock exactly. The other 13 diverge somewhere between token 3 and token 107. Stock matched my saved baseline on all 64, so the baseline is deterministic and the difference comes from my kernel. My kernel differs from stock by up to 3.9e-3 (one fp16 rounding step) on single calls, which is inside vLLM's tolerance. With greedy decoding, one tiny difference can flip a close call between two tokens and change everything after it. I think that's what happened, but I haven't checked it, so I can't say every divergence is that. I also suspect my rounding order differs from vLLM's C++ kernel, which is another thing I haven't tested.

**What I can and can't say.** I got my own kernel running inside vLLM, it passes vLLM's tolerance, and its per-call time in a microbenchmark is lower. I can't say it makes vLLM faster, because end to end it's within noise. I also can't say it's a drop-in replacement, since 13 of 64 outputs changed. I haven't profiled any of this with Nsight Compute, because Kaggle doesn't allow it.

**Still to do.** Compare my output against vLLM's `native` implementation to test the rounding idea, and use `torch.profiler` to split kernel time from call overhead.

## How I used AI

I used Claude Code to write most of the code in this repo, and Claude in chat to plan the project and check my thinking as I went. I'd rather say that plainly, and here's what I did myself:

- I wrote my predictions before each run (v2, v3 and vLLM) and committed them before I saw any results. Some were wrong, and the wrong ones are still in here.
- I went through v1 and v2 line by line and explained the block reduction and why it needs `__syncthreads()` between rounds, in my own words.
- I set up the Kaggle pipeline, ran everything myself, and checked every kernel against a CPU reference before trusting any timing.
- When the results contradicted the bandwidth estimate I'd been given, I wrote that up in "Where my math was off" instead of quietly dropping it.

