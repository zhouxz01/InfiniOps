#ifndef INFINI_OPS_NINETOOTHED_HYGON_OPS_RECURRENT_GATED_DELTA_RULE_H_
#define INFINI_OPS_NINETOOTHED_HYGON_OPS_RECURRENT_GATED_DELTA_RULE_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>

#include "hygon_kernels.hpp"
#include "ninetoothed/ops/recurrent_gated_delta_rule/dispatch.h"

namespace infini::ops {

namespace detail {

struct HygonRecurrentGatedDeltaRuleBackend {
  static constexpr Device::Type kDevice = Device::Type::kHygon;
  using View = ::ninetoothed::hygon::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::hygon::nt_hygon_recurrent_gdr_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::hygon::nt_hygon_recurrent_gdr_fp16;
};

inline bool hygon_gdr_non_overlapping_4d(const Tensor& out) {
  const int64_t b = triton_aot::dim(out, 0);
  const int64_t hv = triton_aot::dim(out, 2);
  const int64_t d = triton_aot::dim(out, 3);
  if (out.strides()[3] != 1) {
    return false;
  }
  if (hv > 1 && out.strides()[2] < d) {
    return false;
  }
  if (b > 1) {
    const int64_t head_span = hv > 1 ? (hv - 1) * out.strides()[2] + d : d;
    if (out.strides()[0] < head_span) {
      return false;
    }
  }
  return true;
}

inline bool hygon_gdr_disjoint_state_out(const Tensor& state,
                                         const Tensor& out) {
  const auto s = reinterpret_cast<std::uintptr_t>(state.data());
  const auto o = reinterpret_cast<std::uintptr_t>(out.data());
  if (!s || !o || state.numel() == 0 || out.numel() == 0) {
    return true;
  }
  const std::size_t s_bytes = state.numel() * 2;
  const int64_t b = triton_aot::dim(out, 0);
  const int64_t hv = triton_aot::dim(out, 2);
  const int64_t d = triton_aot::dim(out, 3);
  const int64_t o_span = (b > 1 ? (b - 1) * out.strides()[0] : 0) +
                         (hv > 1 ? (hv - 1) * out.strides()[2] : 0) + d;
  const std::size_t o_bytes = static_cast<std::size_t>(o_span) * 2;
  return s <= o ? (o - s) >= s_bytes : (s - o) >= o_bytes;
}

}  // namespace detail

template <>
class Operator<RecurrentGatedDeltaRule, Device::Type::kHygon, 9>
    : public triton_aot::RecurrentGatedDeltaRuleDispatch<
          detail::HygonRecurrentGatedDeltaRuleBackend> {
 public:
  using RecurrentGatedDeltaRuleDispatch::RecurrentGatedDeltaRuleDispatch;
  using RecurrentGatedDeltaRuleDispatch::operator();

  static bool supports(const Tensor q, const Tensor k, const Tensor v,
                       const Tensor g, const Tensor beta, Tensor initial_state,
                       const std::optional<Tensor> initial_state_indices,
                       const std::optional<Tensor> final_state_indices,
                       Tensor out, std::optional<Tensor> final_state,
                       bool use_qk_l2norm) {
    if (q.ndim() != 4 || q.size(0) == 0 || q.size(2) == 0 ||
        k.shape() != q.shape() || v.ndim() != 4 || v.size(0) != q.size(0) ||
        v.size(1) != q.size(1) || v.size(2) == 0 ||
        v.size(2) % q.size(2) != 0 || out.shape() != v.shape() ||
        g.shape() != Tensor::Shape{q.size(0), q.size(1), v.size(2)} ||
        beta.shape() != g.shape() || initial_state.ndim() != 4 ||
        initial_state.size(0) == 0 || initial_state.size(1) != v.size(2) ||
        initial_state.size(2) != v.size(3) ||
        initial_state.size(3) != q.size(3)) {
      return false;
    }
    if (!initial_state_indices || !final_state_indices ||
        initial_state_indices->device() != q.device() ||
        final_state_indices->device() != q.device() ||
        initial_state_indices->shape() != Tensor::Shape{q.size(0)} ||
        final_state_indices->shape() != Tensor::Shape{q.size(0)}) {
      return false;
    }
    if (!RecurrentGatedDeltaRuleDispatch::supports(
            q, k, v, g, beta, initial_state, initial_state_indices,
            final_state_indices, out, final_state, use_qk_l2norm)) {
      return false;
    }
    return detail::hygon_gdr_non_overlapping_4d(out) &&
           detail::hygon_gdr_disjoint_state_out(initial_state, out);
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor g, const Tensor beta, Tensor initial_state,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_state,
                  bool use_qk_l2norm) const override {
    if (!q.data() || !k.data() || !v.data() || !g.data() || !beta.data() ||
        !initial_state.data() || !out.data() ||
        !supports(q, k, v, g, beta, initial_state, initial_state_indices,
                  final_state_indices, out, final_state, use_qk_l2norm)) {
      throw std::invalid_argument("Invalid Hygon recurrent delta invocation");
    }

    using View = ::ninetoothed::hygon::View;
    using Arg = triton_aot::TritonArg<View>;

    const int64_t b_req = triton_aot::dim(q, 0);
    const int64_t hk = triton_aot::dim(q, 2);
    const int64_t hv = triton_aot::dim(v, 2);
    const int64_t group_ratio = hv / hk;
    const int64_t use_l2 = use_qk_l2norm ? 1 : 0;

    const int64_t q_s0 = q.strides()[0];
    const int64_t q_s2 = q.strides()[2];
    const int64_t k_s0 = k.strides()[0];
    const int64_t k_s2 = k.strides()[2];
    const int64_t v_s0 = v.strides()[0];
    const int64_t v_s2 = v.strides()[2];
    const int64_t g_s0 = g.strides()[0];
    const int64_t g_s2 = g.strides()[2];
    const int64_t b_s0 = beta.strides()[0];
    const int64_t b_s2 = beta.strides()[2];
    const int64_t o_s0 = out.strides()[0];
    const int64_t o_s2 = out.strides()[2];

    const uint64_t grid = static_cast<uint64_t>(b_req * hv * 8);
    triton_aot::launch_by_dtype<View>(
        detail::HygonRecurrentGatedDeltaRuleBackend::kKernelBf16,
        detail::HygonRecurrentGatedDeltaRuleBackend::kKernelFp16, q, grid,
        stream_,
        {triton_aot::ptr_arg<View>(q.data()),
         triton_aot::ptr_arg<View>(k.data()),
         triton_aot::ptr_arg<View>(v.data()),
         triton_aot::ptr_arg<View>(g.data()),
         triton_aot::ptr_arg<View>(beta.data()),
         triton_aot::ptr_arg<View>(initial_state.data()),
         triton_aot::ptr_arg<View>(initial_state_indices->data()),
         triton_aot::ptr_arg<View>(final_state_indices->data()),
         triton_aot::ptr_arg<View>(out.data()),
         Arg{&hv},
         Arg{&group_ratio},
         Arg{&q_s0},
         Arg{&q_s2},
         Arg{&k_s0},
         Arg{&k_s2},
         Arg{&v_s0},
         Arg{&v_s2},
         Arg{&g_s0},
         Arg{&g_s2},
         Arg{&b_s0},
         Arg{&b_s2},
         Arg{&o_s0},
         Arg{&o_s2},
         Arg{&use_l2}});
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_HYGON_OPS_RECURRENT_GATED_DELTA_RULE_H_
