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