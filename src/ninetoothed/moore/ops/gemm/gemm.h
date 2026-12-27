#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_GEMM_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_GEMM_H_

#include <cstdint>
#include <optional>

#include "base/gemm.h"
#include "moore_kernels.hpp"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kMoore, 9> : public Gemm {
 public:
  using Gemm::Gemm;
  using Gemm::operator();

  bool capture_safe() const override { return true; }

  static bool supports(const Config& config, const Tensor a, const Tensor b,
                       Tensor y) {
    return supports(config, a, b, std::nullopt, std::nullopt, std::nullopt,
                    std::nullopt, std::nullopt, y);
  }

  static bool supports(const Config& config, const Tensor a, const Tensor b,
                       const std::optional<Tensor> c, std::optional<float>,
                       std::optional<float> beta, std::optional<int> trans_a,
                       std::optional<int> trans_b, Tensor y) {
    using namespace triton_aot;
    if (GemmConfig::PrecisionFrom(config) !=
        GemmConfig::Fp32Precision::DefaultFast) {
      return false;
    }
    if (c.has_value() || beta.value_or(0.0f) != 0.0f) {
      return false;
    }
    if (static_cast<bool>(trans_a.value_or(0))) {
      return false;
    }
    if (a.ndim() != 2 || b.ndim() != 2 || y.ndim() != 2) {
      return false;
    }
    if (!all_on_device(Device::Type::kMoore, a, b, y) ||
        !all_same_dtype(a, b, y) || !all_aligned_16(a, b, y)) {
      return false;
    }

    const bool tb = static_cast<bool>(trans_b.value_or(0));
    const int64_t m = dim(y, 0);
    const int64_t n = dim(y, 1);
    const int64_t k = dim(a, 1);
    if (dim(a, 0) != m || k < 1024 || k % 16 != 0) {
      return false;
    }
    if (a.stride(1) != 1 || y.stride(1) != 1) {
      return false;
    }
    if (!tb) {
      if (dim(b, 0) != k || dim(b, 1) != n || b.stride(0) != 1 ||
          b.stride(1) < k || b.stride(1) % 16 != 0) {
        return false;
      }
    } else {
      if (dim(b, 0) != n || dim(b, 1) != k || b.stride(1) != 1 ||
          b.stride(0) < k || b.stride(0) % 16 != 0) {
        return false;
      }
    }
    if (m == 1 && n >= 32 && n % 16 == 0) {
      return true;
    }
    if (m < 1 || m > 16 || a.stride(0) < k || a.stride(0) % 16 != 0 ||
        y.stride(0) < n) {
      return false;
    }
    if (n >= 16 && n <= 64) {
      return true;
    }
    return m >= 2 && n >= 16384 && n <= 65536 && k % 64 == 0 && n % 64 == 0 &&
           y.stride(0) % 16 == 0;
  }

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor>,
                  std::optional<float> alpha, std::optional<float>,
                  std::optional<int>, std::optional<int> trans_b,
                  Tensor y) const override {
    using namespace triton_aot;
    using View = ::ninetoothed::moore::View;
    using Arg = TritonArg<View>;

    const bool tb = static_cast<bool>(trans_b.value_or(trans_b_));
    const int64_t m = dim(y, 0);
    const int64_t n = dim(y, 1);
    const int64_t k = dim(a, 1);
    const int64_t w_s0 = tb ? b.stride(0) : b.stride(1);
    const float alpha_val = alpha.value_or(alpha_);

    if (m == 1 && n >= 32 && n % 16 == 0) {
      const uint64_t grid = div_up(n, 4);
      launch_by_dtype<View>(::ninetoothed::moore::nt_moore_gemv_1stage_bf16,
                            ::ninetoothed::moore::nt_moore_gemv_1stage_fp16, a,
                            grid, stream_,
                            {ptr_arg<View>(a.data()), ptr_arg<View>(b.data()),
                             ptr_arg<View>(y.data()), Arg{&n}, Arg{&k},
                             Arg{&w_s0}, Arg{&alpha_val}});
      return;
    }

    const int64_t a_s0 = a.stride(0);
    const int64_t o_s0 = y.stride(0);
    if (n <= 64) {
      const uint64_t grid = div_up(m, 2) * static_cast<uint64_t>(n);
      launch_by_dtype<View>(
          ::ninetoothed::moore::nt_moore_gemm_narrow_n_bf16,
          ::ninetoothed::moore::nt_moore_gemm_narrow_n_fp16, a, grid, stream_,
          {ptr_arg<View>(a.data()), ptr_arg<View>(b.data()),
           ptr_arg<View>(y.data()), Arg{&m}, Arg{&n}, Arg{&k}, Arg{&a_s0},
           Arg{&w_s0}, Arg{&o_s0}, Arg{&alpha_val}});
      return;
    }

    const uint64_t grid = div_up(n, 64);
    launch_by_dtype<View>(
        ::ninetoothed::moore::nt_moore_gemm_skinny_wide_bf16,
        ::ninetoothed::moore::nt_moore_gemm_skinny_wide_fp16, a, grid, stream_,
        {ptr_arg<View>(a.data()), ptr_arg<View>(b.data()),
         ptr_arg<View>(y.data()), Arg{&m}, Arg{&n}, Arg{&k}, Arg{&a_s0},
         Arg{&w_s0}, Arg{&o_s0}, Arg{&alpha_val}});
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_GEMM_H_
