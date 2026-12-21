// RMSNorm v3: v2 with float4 loads/stores and warp shuffles. One block of 256
// threads per row; thread t handles float4s t, t+256, t+512, ...
// Each warp reduces to one sum through registers, then the 8 warp sums are
// combined through shared memory with a single barrier.
//
// Requires hidden % 4 == 0, which also keeps every row 16-byte aligned.
//
// Build: nvcc -O3 -std=c++17 -o rmsnorm_v3 kernels/rmsnorm_v3.cu
// Run:   ./rmsnorm_v3 <rows> <hidden>
#include "harness.cuh"

constexpr int kBlockSize = 256;
constexpr int kWarpSize = 32;
constexpr int kWarps = kBlockSize / kWarpSize;

__global__ void rmsnorm_v3(const float* __restrict__ x, const float* __restrict__ weight,
                           float* __restrict__ y, int hidden, float eps) {
  __shared__ float warp_sum[kWarps];

  const int t = threadIdx.x;
  const int vecs = hidden / 4;
  const size_t offset = static_cast<size_t>(blockIdx.x) * hidden;
  const float4* x_row = reinterpret_cast<const float4*>(x + offset);
  const float4* w_vec = reinterpret_cast<const float4*>(weight);
  float4* y_row = reinterpret_cast<float4*>(y + offset);

  // Threads with no elements (hidden < 1024) must contribute zero: they still
  // take part in the shuffles below.
  float sum = 0.0f;
  for (int i = t; i < vecs; i += kBlockSize) {
    const float4 v = x_row[i];
    sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }

  // Only lane 0 ends up with the full warp sum; the other lanes hold leftovers.
  for (int shift = kWarpSize / 2; shift > 0; shift /= 2) {
    sum += __shfl_down_sync(0xffffffffu, sum, shift);
  }
  if (t % kWarpSize == 0) warp_sum[t / kWarpSize] = sum;
  __syncthreads();

  // Every thread adds the 8 warp sums itself, in the same order, so all get the
  // same scale without the extra barriers a tree would need.
  float total = 0.0f;
  for (int w = 0; w < kWarps; ++w) total += warp_sum[w];

  const float scale = rsqrtf(total / hidden + eps);
  for (int i = t; i < vecs; i += kBlockSize) {
    const float4 v = x_row[i];
    const float4 g = w_vec[i];
    y_row[i] = make_float4(v.x * scale * g.x, v.y * scale * g.y,
                           v.z * scale * g.z, v.w * scale * g.w);
  }
}

int main(int argc, char** argv) {
  // Malformed arguments fall through to the harness, which reports them.
  int hidden = 0;
  if (argc == 3 && harness::parse_dim(argv[2], &hidden) && hidden % 4 != 0) {
    std::fprintf(stderr, "rmsnorm_v3: hidden must be divisible by 4, got %d\n", hidden);
    return 2;
  }
  return harness::run(argc, argv, "rmsnorm_v3",
                      [](const float* x, const float* weight, float* y, int rows, int hidden,
                         float eps) {
                        rmsnorm_v3<<<rows, kBlockSize>>>(x, weight, y, hidden, eps);
                      });
}
