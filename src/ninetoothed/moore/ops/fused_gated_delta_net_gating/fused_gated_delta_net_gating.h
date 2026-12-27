#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_FUSED_GATED_DELTA_NET_GATING_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_FUSED_GATED_DELTA_NET_GATING_H_

#include <cstdint>
#include <stdexcept>

#include "moore_kernels.hpp"
#include "ninetoothed/ops/fused_gated_delta_net_gating/dispatch.h"

namespace infini::ops {

namespace detail {

struct MooreFusedGatedDeltaNetGatingBackend {
  static constexpr Device::Type kDevice = Device::Type::kMoore;
  using View = ::ninetoothed::moore::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::moore::nt_moore_gdn_gating_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::moore::nt_moore_gdn_gating_fp16;
};

inline bool dense_strides(const Tensor& tensor) {
  if (tensor.IsContiguous()) {
    return true;
  }
  int64_t expected = 1;
  for (int64_t i = static_cast<int64_t>(tensor.ndim()) - 1; i >= 0; --i) {
    if (tensor.size(i) == 1) {
      continue;
    }
    if (tensor.stride(i) != expected) {
      return false;
    }
    expected *= static_cast<int64_t>(tensor.size(i));
  }
  return true;
}

inline bool is_dense_linear(const Tensor& A_log, const Tensor& a,
                            const Tensor& b, const Tensor& dt_bias,
                            const Tensor& g, const Tensor& beta_output) {
  // Native fallback only asserts this contract in debug builds.
  if (a.ndim() != 3 || b.shape() != a.shape() || g.shape() != a.shape() ||
      beta_output.shape() != a.shape() || A_log.ndim() != 1 ||
      dt_bias.ndim() != 1 || A_log.size(0) != a.size(2) ||
      dt_bias.size(0) != a.size(2)) {
    throw std::invalid_argument(
        "Gating requires matching [B,T,H] tensors and [H] parameters");
  }
  return dense_strides(a) && dense_strides(b) && dense_strides(g) &&
         dense_strides(beta_output);
}

}  // namespace detail

template <>
class Operator<FusedGatedDeltaNetGating, Device::Type::kMoore, 9>
    : public triton_aot::FusedGatedDeltaNetGatingDispatch<
          detail::MooreFusedGatedDeltaNetGatingBackend> {
 public:
  using FusedGatedDeltaNetGatingDispatch::FusedGatedDeltaNetGatingDispatch;
  using FusedGatedDeltaNetGatingDispatch::operator();

  static bool supports(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, float,
                       float, Tensor g, Tensor beta_output) {
    using namespace triton_aot;
    return detail::is_dense_linear(A_log, a, b, dt_bias, g, beta_output) &&
           all_on_device(Device::Type::kMoore, a, b, A_log, dt_bias, g,
                         beta_output) &&
           all_same_dtype(a, b, A_log, dt_bias) &&
           g.dtype() == DataType::kFloat32 &&
           beta_output.dtype() == DataType::kFloat32 && A_log.IsContiguous() &&
           dt_bias.IsContiguous() &&
           all_aligned_16(A_log, a, b, dt_bias, g, beta_output) &&
           a.numel() > 0;
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_FUSED_GATED_DELTA_NET_GATING_H_
