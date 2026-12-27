#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_FUSED_GATED_DELTA_NET_GATING_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_FUSED_GATED_DELTA_NET_GATING_H_

#include <cstdint>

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

inline bool is_dense_linear(const Tensor& tensor) {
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
    return all_on_device(Device::Type::kMoore, a, b, A_log, dt_bias, g,
                         beta_output) &&
           all_same_dtype(a, b, A_log, dt_bias) &&
           g.dtype() == DataType::kFloat32 &&
           beta_output.dtype() == DataType::kFloat32 && a.ndim() == 3 &&
           b.ndim() == 3 && g.ndim() == 3 && beta_output.ndim() == 3 &&
           A_log.IsContiguous() && dt_bias.IsContiguous() &&
           detail::is_dense_linear(a) && detail::is_dense_linear(b) &&
           detail::is_dense_linear(g) && detail::is_dense_linear(beta_output) &&
           all_aligned_16(A_log, a, b, dt_bias, g, beta_output) &&
           a.numel() > 0;
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_FUSED_GATED_DELTA_NET_GATING_H_
