#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FUSED_GATED_DELTA_NET_GATING_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FUSED_GATED_DELTA_NET_GATING_H_

#include <cstdint>
#include <stdexcept>

#include "base/fused_gated_delta_net_gating.h"
#include "iluvatar_kernels.hpp"
#include "ninetoothed/iluvatar/outputs.hpp"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops {

template <>
class Operator<FusedGatedDeltaNetGating, Device::Type::kIluvatar, 9>
    : public FusedGatedDeltaNetGating {
 public:
  using FusedGatedDeltaNetGating::FusedGatedDeltaNetGating;
  using FusedGatedDeltaNetGating::operator();

  bool capture_safe() const override { return true; }

  static bool supports(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, float,
                       float, Tensor g, Tensor beta_output) {
    // Native fallback only asserts this contract in debug builds.
    if (a.ndim() != 3 || b.shape() != a.shape() || g.shape() != a.shape() ||
        beta_output.shape() != a.shape() || A_log.ndim() != 1 ||
        dt_bias.ndim() != 1 || A_log.size(0) != a.size(2) ||
        dt_bias.size(0) != a.size(2)) {
      throw std::invalid_argument(
          "Gating requires matching [B,T,H] tensors and [H] parameters");
    }
    if (!triton_aot::all_on_device(Device::Type::kIluvatar, a, b, A_log,
                                   dt_bias, g, beta_output) ||
        !triton_aot::all_same_dtype(a, b, A_log, dt_bias) ||
        g.dtype() != DataType::kFloat32 ||
        beta_output.dtype() != DataType::kFloat32 ||
        !triton_aot::all_contiguous(A_log, dt_bias) ||
        !triton_aot::all_aligned_16(A_log, dt_bias, g, beta_output) ||
        a.numel() == 0) {
      return false;
    }
    iluvatar::require_disjoint(g, beta_output, sizeof(float));
    if (triton_aot::all_contiguous(a, b, g, beta_output)) {
      return true;
    }
    const bool single_axis = (a.size(0) == 1 || a.size(1) == 1);
    return single_axis && a.strides()[2] == 1 && b.strides()[2] == 1 &&
           g.strides()[2] == 1 && beta_output.strides()[2] == 1;
  }

  void operator()(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, float beta,
                  float threshold, Tensor g,
                  Tensor beta_output) const override {
    if (!A_log.data() || !a.data() || !b.data() || !dt_bias.data() ||
        !g.data() || !beta_output.data() ||
        !supports(A_log, a, b, dt_bias, beta, threshold, g, beta_output)) {
      throw std::invalid_argument("Invalid Iluvatar gating invocation");
    }
    using View = ::ninetoothed::iluvatar::View;
    using Arg = triton_aot::TritonArg<View>;

    const int64_t total = triton_aot::count(a);
    const int64_t hidden = triton_aot::dim(a, 2);
    const bool contig = triton_aot::all_contiguous(a, b, g, beta_output);
    const bool dim0_rows = triton_aot::dim(a, 0) > 1;
    const int64_t a_s0 =
        contig ? hidden : (dim0_rows ? a.strides()[0] : a.strides()[1]);
    const int64_t b_s0 =
        contig ? hidden : (dim0_rows ? b.strides()[0] : b.strides()[1]);
    const int64_t g_s0 =
        contig ? hidden : (dim0_rows ? g.strides()[0] : g.strides()[1]);
    const int64_t beta_s0 = contig ? hidden
                                   : (dim0_rows ? beta_output.strides()[0]
                                                : beta_output.strides()[1]);
    const uint64_t grid = triton_aot::div_up(total, 256);

    triton_aot::launch_by_dtype<View>(
        ::ninetoothed::iluvatar::nt_iluvatar_gdn_gating_bf16,
        ::ninetoothed::iluvatar::nt_iluvatar_gdn_gating_fp16, a, grid, stream_,
        {triton_aot::ptr_arg<View>(A_log.data()),
         triton_aot::ptr_arg<View>(a.data()),
         triton_aot::ptr_arg<View>(b.data()),
         triton_aot::ptr_arg<View>(dt_bias.data()),
         triton_aot::ptr_arg<View>(g.data()),
         triton_aot::ptr_arg<View>(beta_output.data()), Arg{&total},
         Arg{&hidden}, Arg{&a_s0}, Arg{&b_s0}, Arg{&g_s0}, Arg{&beta_s0},
         Arg{&beta}, Arg{&threshold}});
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FUSED_GATED_DELTA_NET_GATING_H_
