// RMSNorm for float16 activations: the v3 design (kernels/rmsnorm_v3.cu) with
// 128-thread blocks and 8 halves per load, exposed to PyTorch.
//
//   rmsnorm_fp16(x, weight, eps) -> y
//   x: contiguous (tokens, hidden) float16 CUDA tensor; weight: float16 (hidden,)
//
// Matches vLLM's reference rms_norm and Hugging Face's Qwen2RMSNorm:
//   x32 = x.float(); y = (x32 * rsqrt(mean(x32^2) + eps)).to(fp16) * weight
// Squares are summed in float32. The normalized value is rounded to fp16
// before the weight multiply, exactly as the reference does.
//
// Built with torch.utils.cpp_extension.load_inline (see run_kernel/check_fp16.py),
// which supplies the Python binding from the declaration of rmsnorm_fp16.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>

#include <climits>
#include <cstdint>

namespace {

constexpr int kBlockSize = 128;
constexpr int kWarpSize = 32;
constexpr int kWarps = kBlockSize / kWarpSize;
constexpr int kVec = 8;  // halves per 16-byte uint4

// Sum of `value` over the block, returned to every thread. Same scheme as v3:
// shuffle within each warp, then every thread adds the warp sums in order.
__device__ __forceinline__ float block_sum(float value) {
  __shared__ float warp_sum[kWarps];
  for (int shift = kWarpSize / 2; shift > 0; shift /= 2) {
    value += __shfl_down_sync(0xffffffffu, value, shift);
  }
  if (threadIdx.x % kWarpSize == 0) warp_sum[threadIdx.x / kWarpSize] = value;
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < kWarps; ++w) total += warp_sum[w];
  return total;
}

// (x * scale) rounded to fp16, then times the weight with one fp16 rounding.
// The product of two halves is exact in float, so this equals an fp16 multiply.
__device__ __forceinline__ __half normalize(__half x, float scale, __half w) {
  const __half n = __float2half(__half2float(x) * scale);
  return __float2half(__half2float(n) * __half2float(w));
}

// Fast path: hidden % 8 == 0 and all pointers 16-byte aligned.
// Threads with no elements (hidden < 1024) contribute zero to the sum.
__global__ void rmsnorm_fp16_vec8(const __half* __restrict__ x, const __half* __restrict__ weight,
                                  __half* __restrict__ y, int hidden, float eps) {
  const int vecs = hidden / kVec;
  const size_t offset = static_cast<size_t>(blockIdx.x) * hidden;
  const uint4* x_row = reinterpret_cast<const uint4*>(x + offset);
  const uint4* w_vec = reinterpret_cast<const uint4*>(weight);
  uint4* y_row = reinterpret_cast<uint4*>(y + offset);

  float sum = 0.0f;
  for (int i = threadIdx.x; i < vecs; i += kBlockSize) {
    const uint4 v = x_row[i];
    const __half2* pairs = reinterpret_cast<const __half2*>(&v);
#pragma unroll
    for (int j = 0; j < kVec / 2; ++j) {
      const float2 f = __half22float2(pairs[j]);
      sum += f.x * f.x + f.y * f.y;
    }
  }
  const float scale = rsqrtf(block_sum(sum) / hidden + eps);

  for (int i = threadIdx.x; i < vecs; i += kBlockSize) {
    const uint4 v = x_row[i];
    const uint4 g = w_vec[i];
    uint4 out;
    const __half* xh = reinterpret_cast<const __half*>(&v);
    const __half* gh = reinterpret_cast<const __half*>(&g);
    __half* oh = reinterpret_cast<__half*>(&out);
#pragma unroll
    for (int j = 0; j < kVec; ++j) oh[j] = normalize(xh[j], scale, gh[j]);
    y_row[i] = out;
  }
}

// Fallback: one half at a time, for any hidden and any alignment.
__global__ void rmsnorm_fp16_scalar(const __half* __restrict__ x, const __half* __restrict__ weight,
                                    __half* __restrict__ y, int hidden, float eps) {
  const size_t offset = static_cast<size_t>(blockIdx.x) * hidden;
  const __half* x_row = x + offset;
  __half* y_row = y + offset;

  float sum = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += kBlockSize) {
    const float f = __half2float(x_row[i]);
    sum += f * f;
  }
  const float scale = rsqrtf(block_sum(sum) / hidden + eps);

  for (int i = threadIdx.x; i < hidden; i += kBlockSize) {
    y_row[i] = normalize(x_row[i], scale, weight[i]);
  }
}

bool aligned16(const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; }

}  // namespace

// ---- PyTorch binding

torch::Tensor rmsnorm_fp16(torch::Tensor x, torch::Tensor weight, double eps) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "rmsnorm_fp16: x and weight must be CUDA tensors");
  TORCH_CHECK(x.device() == weight.device(), "rmsnorm_fp16: x and weight must be on the same device");
  TORCH_CHECK(x.scalar_type() == at::kHalf && weight.scalar_type() == at::kHalf,
              "rmsnorm_fp16: x and weight must be float16");
  TORCH_CHECK(x.dim() == 2 && x.is_contiguous(),
              "rmsnorm_fp16: x must be a contiguous (tokens, hidden) tensor");
  TORCH_CHECK(weight.dim() == 1 && weight.is_contiguous() && weight.size(0) == x.size(1),
              "rmsnorm_fp16: weight must be a contiguous tensor of size hidden");
  TORCH_CHECK(x.size(0) <= INT_MAX && x.size(1) <= INT_MAX, "rmsnorm_fp16: x is too large");

  const c10::cuda::CUDAGuard guard(x.device());
  torch::Tensor y = torch::empty_like(x);
  if (y.numel() == 0) return y;

  const int tokens = static_cast<int>(x.size(0));
  const int hidden = static_cast<int>(x.size(1));
  const auto* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const auto* wp = reinterpret_cast<const __half*>(weight.data_ptr<at::Half>());
  auto* yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (hidden % kVec == 0 && aligned16(xp) && aligned16(wp) && aligned16(yp)) {
    rmsnorm_fp16_vec8<<<tokens, kBlockSize, 0, stream>>>(xp, wp, yp, hidden, static_cast<float>(eps));
  } else {
    rmsnorm_fp16_scalar<<<tokens, kBlockSize, 0, stream>>>(xp, wp, yp, hidden, static_cast<float>(eps));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
