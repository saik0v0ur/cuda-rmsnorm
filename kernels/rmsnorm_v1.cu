// RMSNorm v1: one thread per row. Each thread reduces its row, then scales it.
// Baseline: neighbouring threads read addresses `hidden` floats apart, so
// memory accesses are not coalesced, and parallelism is limited to `rows`.
//
// Build: nvcc -O3 -std=c++17 -o rmsnorm_v1 kernels/rmsnorm_v1.cu
// Run:   ./rmsnorm_v1 <rows> <hidden>
#include "harness.cuh"

constexpr int kBlockSize = 256;

__global__ void rmsnorm_v1(const float* __restrict__ x, const float* __restrict__ weight,
                           float* __restrict__ y, int rows, int hidden, float eps) {
  const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= static_cast<size_t>(rows)) return;

  const float* x_row = x + row * hidden;
  float* y_row = y + row * hidden;

  float sum = 0.0f;
  for (int h = 0; h < hidden; ++h) sum += x_row[h] * x_row[h];

  const float scale = rsqrtf(sum / hidden + eps);
  for (int h = 0; h < hidden; ++h) y_row[h] = x_row[h] * scale * weight[h];
}

int main(int argc, char** argv) {
  return harness::run(argc, argv, "rmsnorm_v1",
                      [](const float* x, const float* weight, float* y, int rows, int hidden,
                         float eps) {
                        const int blocks = (rows - 1) / kBlockSize + 1;
                        rmsnorm_v1<<<blocks, kBlockSize>>>(x, weight, y, rows, hidden, eps);
                      });
}
