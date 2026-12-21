// Benchmark harness for RMSNorm kernels on float32, row-major (rows, hidden):
//   y = x * rsqrt(mean(x^2) + eps) * weight
//
// Usage:  <binary> <rows> <hidden>
// Stdout: kernel,rows,hidden,median_us,max_rel_err   (one line, no header)
// Exit:   0 ok, 1 max relative error above tolerance, 2 usage or runtime error
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

#define CUDA_CHECK(expr)                                                  \
  do {                                                                    \
    cudaError_t err_ = (expr);                                            \
    if (err_ != cudaSuccess) {                                            \
      std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #expr,  \
                   cudaGetErrorString(err_));                             \
      std::exit(2);                                                       \
    }                                                                     \
  } while (0)

namespace harness {

constexpr int kWarmupRuns = 10;
constexpr int kTimedRuns = 50;
constexpr float kEps = 1e-6f;
constexpr double kMaxRelErr = 1e-5;

inline bool parse_dim(const char* s, int* out) {
  char* end = nullptr;
  errno = 0;
  const long v = std::strtol(s, &end, 10);
  if (end == s || *end != '\0' || errno != 0 || v < 1 || v > INT_MAX) return false;
  *out = static_cast<int>(v);
  return true;
}

// Compares y against a double-precision reference. Returns infinity if any
// output is NaN/inf, or is nonzero where the reference is exactly zero.
inline double max_rel_error(const std::vector<float>& x, const std::vector<float>& weight,
                            const std::vector<float>& y, int rows, int hidden) {
  double worst = 0.0;
  for (int r = 0; r < rows; ++r) {
    const size_t base = static_cast<size_t>(r) * hidden;
    double sum = 0.0;
    for (int h = 0; h < hidden; ++h) {
      const double v = x[base + h];
      sum += v * v;
    }
    const double scale = 1.0 / std::sqrt(sum / hidden + static_cast<double>(kEps));
    for (int h = 0; h < hidden; ++h) {
      const double ref = x[base + h] * scale * weight[h];
      const double got = y[base + h];
      if (got == ref) continue;
      const double err = std::fabs(got - ref) / std::fabs(ref);
      if (!std::isfinite(err)) return std::numeric_limits<double>::infinity();
      worst = std::max(worst, err);
    }
  }
  return worst;
}

// launch(x, weight, y, rows, hidden, eps) must enqueue the kernel on the
// default stream. All pointers are device pointers.
template <typename Launch>
int run(int argc, char** argv, const char* name, Launch launch) {
  int rows = 0, hidden = 0;
  if (argc != 3 || !parse_dim(argv[1], &rows) || !parse_dim(argv[2], &hidden)) {
    std::fprintf(stderr, "usage: %s <rows> <hidden>  (positive integers)\n", argv[0]);
    return 2;
  }

  const size_t n = static_cast<size_t>(rows) * hidden;
  std::vector<float> x(n), weight(hidden), y(n);
  std::mt19937 rng(42);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::uniform_real_distribution<float> uniform(0.5f, 1.5f);
  for (float& v : x) v = normal(rng);
  for (float& v : weight) v = uniform(rng);

  const size_t x_bytes = n * sizeof(float);
  const size_t w_bytes = weight.size() * sizeof(float);
  float *d_x = nullptr, *d_weight = nullptr, *d_y = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, x_bytes));
  CUDA_CHECK(cudaMalloc(&d_weight, w_bytes));
  CUDA_CHECK(cudaMalloc(&d_y, x_bytes));
  CUDA_CHECK(cudaMemcpy(d_x, x.data(), x_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_weight, weight.data(), w_bytes, cudaMemcpyHostToDevice));
  // All-ones bytes are NaN, so any element the kernel fails to write is caught.
  CUDA_CHECK(cudaMemset(d_y, 0xFF, x_bytes));

  for (int i = 0; i < kWarmupRuns; ++i) {
    launch(d_x, d_weight, d_y, rows, hidden, kEps);
    CUDA_CHECK(cudaGetLastError());
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> us(kTimedRuns);
  for (float& t : us) {
    CUDA_CHECK(cudaEventRecord(start));
    launch(d_x, d_weight, d_y, rows, hidden, kEps);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    t = ms * 1000.0f;
  }
  std::sort(us.begin(), us.end());
  const double median_us = 0.5 * (us[(kTimedRuns - 1) / 2] + us[kTimedRuns / 2]);

  CUDA_CHECK(cudaMemcpy(y.data(), d_y, x_bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_weight));
  CUDA_CHECK(cudaFree(d_y));

  const double err = max_rel_error(x, weight, y, rows, hidden);
  std::printf("%s,%d,%d,%.3f,%.3e\n", name, rows, hidden, median_us, err);
  if (err > kMaxRelErr) {
    std::fprintf(stderr, "%s: max relative error %.3e exceeds %.0e\n", name, err, kMaxRelErr);
    return 1;
  }
  return 0;
}

}  // namespace harness
