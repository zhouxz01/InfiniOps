#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_RECURRENT_GATED_DELTA_RULE_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_RECURRENT_GATED_DELTA_RULE_H_

#include <cstdint>
#include <optional>

#include "iluvatar_kernels.hpp"
#include "ninetoothed/iluvatar/checked_indices.hpp"
#include "ninetoothed/iluvatar/outputs.hpp"
#include "ninetoothed/ops/recurrent_gated_delta_rule/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarRecurrentGatedDeltaRuleBackend {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_recurrent_gdr_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_recurrent_gdr_fp16;
};

}  // namespace detail

template <>
class Operator<RecurrentGatedDeltaRule, Device::Type::kIluvatar, 9>
    : public triton_aot::RecurrentGatedDeltaRuleDispatch<
          detail::IluvatarRecurrentGatedDeltaRuleBackend> {
 public:
  using RecurrentGatedDeltaRuleDispatch::RecurrentGatedDeltaRuleDispatch;
  using RecurrentGatedDeltaRuleDispatch::operator();

  bool capture_safe() const override { return false; }

  static bool supports(const Tensor q, const Tensor k, const Tensor v,
                       const Tensor g, const Tensor beta, Tensor initial_state,
                       const std::optional<Tensor> initial_state_indices,
                       const std::optional<Tensor> final_state_indices,
                       Tensor out, std::optional<Tensor> final_state,
                       bool use_qk_l2norm) {
    if (q.ndim() != 4 || q.size(2) == 0 || k.shape() != q.shape() ||
        v.ndim() != 4 || v.size(0) != q.size(0) || v.size(1) != q.size(1) ||
        v.size(2) == 0 || v.size(2) % q.size(2) != 0 ||
        out.shape() != v.shape() ||
        g.shape() != Tensor::Shape{q.size(0), q.size(1), v.size(2)} ||
        beta.shape() != g.shape() || initial_state.ndim() != 4 ||
        initial_state.size(1) != v.size(2) ||
        initial_state.size(2) != v.size(3) ||
        initial_state.size(3) != q.size(3)) {
      throw std::invalid_argument(
          "Invalid recurrent delta shape or head grouping");
    }
    for (const auto& index : {initial_state_indices, final_state_indices}) {
      if (index && (index->device() != q.device() ||
                    index->shape() != Tensor::Shape{q.size(0)} ||
                    !index->IsContiguous() ||
                    (index->dtype() != DataType::kInt32 &&
                     index->dtype() != DataType::kInt64))) {
        throw std::invalid_argument(
            "Expected one state index per request on the query device");
      }
    }
    if (!q.size(0) ||
        !RecurrentGatedDeltaRuleDispatch::supports(
            q, k, v, g, beta, initial_state, initial_state_indices,
            final_state_indices, out, final_state, use_qk_l2norm))
      return false;
    iluvatar::require_disjoint(initial_state, out, 2);
    return true;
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
      throw std::invalid_argument(
          "Invalid Iluvatar recurrent delta invocation");
    }
    const auto [reads, writes] = iluvatar::read_indices(
        stream_, *initial_state_indices, *final_state_indices);
    for (std::size_t i = 0; i < reads.size(); ++i) {
      if (reads[i] < 0 || writes[i] < 0 ||
          static_cast<std::size_t>(reads[i]) >= initial_state.size(0) ||
          static_cast<std::size_t>(writes[i]) >= initial_state.size(0)) {
        throw std::out_of_range("Recurrent delta state index outside pool");
      }
      for (std::size_t j = 0; j < i; ++j) {
        if (writes[i] == writes[j] || writes[i] == reads[j] ||
            writes[j] == reads[i]) {
          throw std::invalid_argument(
              "Cross-request recurrent state write conflict");
        }
      }
    }
    using View = ::ninetoothed::iluvatar::View;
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

    const uint64_t grid = static_cast<uint64_t>(b_req * hv * 16);
    triton_aot::launch_by_dtype<View>(
        detail::IluvatarRecurrentGatedDeltaRuleBackend::kKernelBf16,
        detail::IluvatarRecurrentGatedDeltaRuleBackend::kKernelFp16, q, grid,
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

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_RECURRENT_GATED_DELTA_RULE_H_
