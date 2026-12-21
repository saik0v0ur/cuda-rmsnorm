# cuda-rmsnorm

RMSNorm written as CUDA kernels, benchmarked on a Kaggle Tesla T4.

`y = x * rsqrt(mean(x^2) + eps) * weight`, on float32 input of shape (rows, hidden).

## Layout

- `kernels/harness.cuh`: timing and correctness check
- `kernels/rmsnorm_v1.cu`: one thread per row
- `run/run.py`: compiles every kernel, sweeps sizes, writes `results.csv`
- `run/kernel-metadata.json`: Kaggle job settings

## Method

Each size is timed with CUDA events after warmup, and the median of 50 runs is reported. Output is compared to a double precision CPU reference, and a run fails if the max relative error is above 1e-5.

To run it:

```
kaggle kernels push -p run/
kaggle kernels status supersmartforce/cuda-rmsnorm
kaggle kernels output supersmartforce/cuda-rmsnorm -p results/
```

## v1 results

Median time in microseconds. All 12 sizes passed the correctness check (commit `e18ad22`).

| rows \ hidden | 512 | 2048 | 4096 | 8192 |
|---|---|---|---|---|
| 1 | 47.1 | 106.5 | 139.1 | 268.1 |
| 64 | 165.9 | 560.5 | 740.3 | 1423.4 |
| 1024 | 509.4 | 2498.7 | 2692.3 | 5234.7 |

Open question: at 1024 rows, going from hidden = 2048 to 4096 adds only about 8% to the time. I don't have an explanation yet.

## v2 predictions

Written before running v2. These are hypotheses, not profiler-confirmed findings.

**Why v2 will be faster.** Each row becomes its own block of 256 threads, so 1024 rows make 1024 blocks that spread over all 40 processors instead of 4. Each thread handles only hidden/256 numbers, and neighbouring threads read neighbouring addresses, so one memory request serves a whole group of 32 threads.

**How the sums are combined.** The threads combine their sums by a tree reduction in shared memory: each thread writes its partial sum, then pairs are added in 8 rounds (256 → 128 → … → 1), with a barrier between rounds. One thread computes the scale, and all 256 use it to write the output.

**Where the gain will be smallest.** I expect the smallest gain at rows = 1, hidden = 512 because there is only one block, so 39 of 40 processors still sit idle. Each thread adds just 2 numbers, so the 8 combining rounds and the fixed launch cost of a few microseconds take up most of the time.
