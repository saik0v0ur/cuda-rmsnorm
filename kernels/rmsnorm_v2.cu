// RMSNorm v2: one block of 256 threads per row. Thread t handles elements
// t, t+256, t+512, ... so neighbouring threads read neighbouring addresses.
// Partial sums are combined by a tree reduction in shared memory.
//
// Build: nvcc -O3 -std=c++17 -o rmsnorm_v2 kernels/rmsnorm_v2.cu
// Run:   ./rmsnorm_v2 <rows> <hidden>
#include "harness.cuh"

constexpr int kBlockSize = 256;
static_assert((kBlockSize & (kBlockSize - 1)) == 0, "tree reduction needs a power of two");

__global__ void rmsnorm_v2(const float* __restrict__ x, const float* __restrict__ weight,
                           float* __restrict__ y, int hidden, float eps) {
  __shared__ float partial[kBlockSize];

  const int t = threadIdx.x;
  const size_t offset = static_cast<size_t>(blockIdx.x) * hidden;
  const float* x_row = x + offset;
  float* y_row = y + offset;

  // Threads with no elements (hidden < 256) contribute zero.
  float sum = 0.0f;
  for (int h = t; h < hidden; h += kBlockSize) sum += x_row[h] * x_row[h];
  partial[t] = sum;

  // Each round folds the upper half of the live sums onto the lower half:
  // 256 -> 128 -> ... -> 1. The barrier makes the previous round's writes visible.
  for (int half = kBlockSize / 2; half > 0; half /= 2) {
    __syncthreads();
    if (t < half) partial[t] += partial[t + half];
  }
  __syncthreads();

  const float scale = rsqrtf(partial[0] / hidden + eps);
  for (int h = t; h < hidden; h += kBlockSize) y_row[h] = x_row[h] * scale * weight[h];
}

int main(int argc, char** argv) {
  return harness::run(argc, argv, "rmsnorm_v2",
                      [](const float* x, const float* weight, float* y, int rows, int hidden,
                         float eps) {
                        rmsnorm_v2<<<rows, kBlockSize>>>(x, weight, y, hidden, eps);
                      });
}
