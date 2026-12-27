#ifndef INFINI_OPS_NINETOOTHED_HYGON_OPS_FUSED_GATED_DELTA_NET_GATING_H_
#define INFINI_OPS_NINETOOTHED_HYGON_OPS_FUSED_GATED_DELTA_NET_GATING_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "hygon_kernels.hpp"
#include "ninetoothed/ops/fused_gated_delta_net_gating/dispatch.h"

namespace infini::ops {

namespace detail {

struct HygonFusedGatedDeltaNetGatingBackend {
  static constexpr Device::Type kDevice = Device::Type::kHygon;
  using View = ::ninetoothed::hygon::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::hygon::nt_hygon_gdn_gating_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::hygon::nt_hygon_gdn_gating_fp16;
};

inline bool hygon_gating_dense_strides(const Tensor& tensor) {
  if (tensor.IsContiguous()) {
    return true;
  }
  int64_t expected = 1;
  for (int64_t i = static_cast<int64_t>(tensor.ndim()) - 1; i >= 0; --i) {
    const auto extent = tensor.size(i);
    if (extent == 1) {
      continue;
    }
    if (tensor.stride(i) != expected) {
      return false;
    }
    if (extent > static_cast<std::size_t>(std::numeric_limits<int64_t>::max()) /
                     static_cast<std::size_t>(expected)) {
      return false;
    }
    expected *= static_cast<int64_t>(extent);
  }
  return true;
}

inline void hygon_gating_require_disjoint(const Tensor& g,
                                          const Tensor& beta_output) {
  const auto x = reinterpret_cast<std::uintptr_t>(g.data());
  const auto y = reinterpret_cast<std::uintptr_t>(beta_output.data());
  const auto n = g.numel();
  if (x && y && n &&
      (x <= y ? (y - x) / sizeof(float) < n : (x - y) / sizeof(float) < n)) {
    throw std::invalid_argument("Aliased gating output tensors");
  }
}

}  // namespace detail

template <>
class Operator<FusedGatedDeltaNetGating, Device::Type::kHygon, 9>
    : public triton_aot::FusedGatedDeltaNetGatingDispatch<
          detail::HygonFusedGatedDeltaNetGatingBackend> {
 public:
  using FusedGatedDeltaNetGatingDispatch::FusedGatedDeltaNetGatingDispatch;
  using FusedGatedDeltaNetGatingDispatch::operator();

  static bool supports(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, float,
                       float, Tensor g, Tensor beta_output) {
    using namespace triton_aot;
    // Native fallback only asserts this contract in debug builds.
    if (a.ndim() != 3 || b.shape() != a.shape() || g.shape() != a.shape() ||
        beta_output.shape() != a.shape() || A_log.ndim() != 1 ||
        dt_bias.ndim() != 1 || A_log.size(0) != a.size(2) ||
        dt_bias.size(0) != a.size(2)) {
      throw std::invalid_argument(
          "Gating requires matching [B,T,H] tensors and [H] parameters");
    }
    if (!all_on_device(Device::Type::kHygon, a, b, A_log, dt_bias, g,
                       beta_output) ||
        !all_same_dtype(a, b, A_log, dt_bias) ||
        g.dtype() != DataType::kFloat32 ||
        beta_output.dtype() != DataType::kFloat32 || !A_log.IsContiguous() ||
        !dt_bias.IsContiguous() ||
        !all_aligned_16(A_log, a, b, dt_bias, g, beta_output) ||
        a.numel() == 0) {
      return false;
    }
    if (!detail::hygon_gating_dense_strides(a) ||
        !detail::hygon_gating_dense_strides(b) ||
        !detail::hygon_gating_dense_strides(g) ||
        !detail::hygon_gating_dense_strides(beta_output)) {
      return false;
    }
    detail::hygon_gating_require_disjoint(g, beta_output);
    return true;
  }

  void operator()(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, float beta,
                  float threshold, Tensor g,
                  Tensor beta_output) const override {
    if (!A_log.data() || !a.data() || !b.data() || !dt_bias.data() ||
        !g.data() || !beta_output.data() ||
        !supports(A_log, a, b, dt_bias, beta, threshold, g, beta_output)) {
      throw std::invalid_argument("Invalid Hygon gating invocation");
    }
    FusedGatedDeltaNetGatingDispatch::operator()(A_log, a, b, dt_bias, beta,
                                                 threshold, g, beta_output);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_HYGON_OPS_FUSED_GATED_DELTA_NET_GATING_H_
