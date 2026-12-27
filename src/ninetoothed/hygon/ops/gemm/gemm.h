#ifndef INFINI_OPS_NINETOOTHED_HYGON_OPS_GEMM_H_
#define INFINI_OPS_NINETOOTHED_HYGON_OPS_GEMM_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>

#include "base/gemm.h"
#include "hygon_kernels.hpp"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops {

namespace detail {

inline bool hygon_gemm_disjoint(const void* a_ptr, std::size_t a_bytes,
                                const void* b_ptr, std::size_t b_bytes) {
  const auto a = reinterpret_cast<std::uintptr_t>(a_ptr);
  const auto b = reinterpret_cast<std::uintptr_t>(b_ptr);
  if (!a || !b || !a_bytes || !b_bytes) {
    return true;
  }
  return a <= b ? (b - a) >= a_bytes : (a - b) >= b_bytes;
}

inline bool hygon_gemv_extract_w_stride(const Tensor& b, int64_t n, int64_t k,
                                        bool trans_b, int64_t& w_s0) {
  if (!trans_b) {
    if (triton_aot::dim(b, 0) != k || triton_aot::dim(b, 1) != n ||
        b.stride(0) != 1 || b.stride(1) < k) {
      return false;
    }
    w_s0 = b.stride(1);
    return true;
  }
  if (triton_aot::dim(b, 0) != n || triton_aot::dim(b, 1) != k ||
      b.stride(1) != 1 || b.stride(0) < k) {
    return false;
  }
  w_s0 = b.stride(0);
  return true;
}

inline bool hygon_gemv_is_narrow(int64_t n, int64_t k, int64_t w_s0) {
  return n >= 1 && n <= 64 && k >= 1024 && k % 1024 == 0 && w_s0 % 1024 == 0;
}

inline bool hygon_gemv_is_main(int64_t n, int64_t k, int64_t w_s0) {
  return n >= 2048 && n <= 17408 && n % 16 == 0 && k >= 2048 && k % 512 == 0 &&
         w_s0 % 512 == 0;
}

}  // namespace detail

template <>
class Operator<Gemm, Device::Type::kHygon, 9> : public Gemm {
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
    if (c.has_value() || beta.value_or(0.0f) != 0.0f ||
        static_cast<bool>(trans_a.value_or(0))) {
      return false;
    }
    if (a.ndim() != 2 || b.ndim() != 2 || y.ndim() != 2) {
      return false;
    }
    if (!all_on_device(Device::Type::kHygon, a, b, y) ||
        !all_same_dtype(a, b, y) || !all_aligned_16(a, b, y)) {
      return false;
    }

    const int64_t m = dim(y, 0);
    const int64_t n = dim(y, 1);
    const int64_t k = dim(a, 1);
    if (m != 1 || dim(a, 0) != 1 || k <= 0 || n <= 0) {
      return false;
    }
    if (a.stride(1) != 1 || a.stride(0) < k || y.stride(1) != 1 ||
        y.stride(0) < n) {
      return false;
    }

    int64_t w_s0 = 0;
    const bool tb = static_cast<bool>(trans_b.value_or(0));
    if (!detail::hygon_gemv_extract_w_stride(b, n, k, tb, w_s0)) {
      return false;
    }
    if (!detail::hygon_gemv_is_narrow(n, k, w_s0) &&
        !detail::hygon_gemv_is_main(n, k, w_s0)) {
      return false;
    }

    if (static_cast<uint64_t>(n) >
            std::numeric_limits<std::size_t>::max() / 2 ||
        static_cast<uint64_t>(k) >
            std::numeric_limits<std::size_t>::max() / 2 ||
        static_cast<uint64_t>(w_s0) > std::numeric_limits<std::size_t>::max() /
                                          (2 * static_cast<uint64_t>(n))) {
      return false;
    }
    const std::size_t a_bytes = static_cast<std::size_t>(k) * 2;
    const std::size_t b_bytes =
        static_cast<std::size_t>(n) * static_cast<std::size_t>(w_s0) * 2;
    const std::size_t y_bytes = static_cast<std::size_t>(n) * 2;
    return detail::hygon_gemm_disjoint(y.data(), y_bytes, a.data(), a_bytes) &&
           detail::hygon_gemm_disjoint(y.data(), y_bytes, b.data(), b_bytes);
  }

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor> c,
                  std::optional<float> alpha, std::optional<float> beta,
                  std::optional<int> trans_a, std::optional<int> trans_b,
                  Tensor y) const override {
    const Config defaults;
    const Config& config = config_ptr_ ? *config_ptr_ : defaults;
    const auto eff_ta = trans_a.value_or(static_cast<int>(trans_a_));
    const auto eff_tb = trans_b.value_or(static_cast<int>(trans_b_));
    if (!a.data() || !b.data() || !y.data() ||
        !supports(config, a, b, c, alpha, beta, eff_ta, eff_tb, y)) {
      throw std::invalid_argument("Invalid Hygon Gemm invocation");
    }

    using View = ::ninetoothed::hygon::View;
    using Arg = triton_aot::TritonArg<View>;

    const int64_t n = triton_aot::dim(y, 1);
    const int64_t k = triton_aot::dim(a, 1);
    const int64_t w_s0 = eff_tb ? b.stride(0) : b.stride(1);
    const float alpha_val = alpha.value_or(alpha_);

    if (detail::hygon_gemv_is_narrow(n, k, w_s0)) {
      const int64_t k_tiles = k / 1024;
      const int64_t w_s0_tiles = w_s0 / 1024;
      const uint64_t grid = static_cast<uint64_t>(n);
      triton_aot::launch_by_dtype<View>(
          ::ninetoothed::hygon::nt_hygon_gemv_narrow_bf16,
          ::ninetoothed::hygon::nt_hygon_gemv_narrow_fp16, a, grid, stream_,
          {triton_aot::ptr_arg<View>(a.data()),
           triton_aot::ptr_arg<View>(b.data()),
           triton_aot::ptr_arg<View>(y.data()), Arg{&n}, Arg{&k_tiles},
           Arg{&w_s0_tiles}, Arg{&alpha_val}});
      return;
    }

    const int64_t k_tiles = k / 512;
    const int64_t w_s0_tiles = w_s0 / 512;
    const uint64_t grid = triton_aot::div_up(n, 4);
    triton_aot::launch_by_dtype<View>(
        ::ninetoothed::hygon::nt_hygon_gemv_1stage_bf16,
        ::ninetoothed::hygon::nt_hygon_gemv_1stage_fp16, a, grid, stream_,
        {triton_aot::ptr_arg<View>(a.data()),
         triton_aot::ptr_arg<View>(b.data()),
         triton_aot::ptr_arg<View>(y.data()), Arg{&n}, Arg{&k_tiles},
         Arg{&w_s0_tiles}, Arg{&alpha_val}});
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_HYGON_OPS_GEMM_H_
