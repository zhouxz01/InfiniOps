#ifndef INFINI_OPS_NINETOOTHED_HYGON_OPS_RECURRENT_GATED_DELTA_RULE_H_
#define INFINI_OPS_NINETOOTHED_HYGON_OPS_RECURRENT_GATED_DELTA_RULE_H_

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif
#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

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
  if (out.ndim() != 4 || out.strides().size() != 4) {
    return false;
  }
  const int64_t b = triton_aot::dim(out, 0);
  const int64_t hv = triton_aot::dim(out, 2);
  const int64_t d = triton_aot::dim(out, 3);
  if (b <= 0 || hv <= 0 || d <= 0 || out.strides()[3] != 1 ||
      out.strides()[2] < 0 || out.strides()[0] < 0) {
    return false;
  }
  if (hv > 1 && out.strides()[2] < d) {
    return false;
  }
  if (b > 1) {
    int64_t head_span = d;
    if (hv > 1) {
      const int64_t s2 = out.strides()[2];
      if (hv - 1 > (std::numeric_limits<int64_t>::max() - d) / s2) {
        return false;
      }
      head_span = (hv - 1) * s2 + d;
    }
    if (out.strides()[0] < head_span) {
      return false;
    }
  }
  return true;
}

inline bool hygon_gdr_out_span_bytes(const Tensor& out, std::size_t& o_bytes) {
  const int64_t b = triton_aot::dim(out, 0);
  const int64_t hv = triton_aot::dim(out, 2);
  const int64_t d = triton_aot::dim(out, 3);
  int64_t span = d;
  if (hv > 1) {
    const int64_t s2 = out.strides()[2];
    if (s2 < 0 || hv - 1 > (std::numeric_limits<int64_t>::max() - span) / s2) {
      return false;
    }
    span += (hv - 1) * s2;
  }
  if (b > 1) {
    const int64_t s0 = out.strides()[0];
    if (s0 < 0 || b - 1 > (std::numeric_limits<int64_t>::max() - span) / s0) {
      return false;
    }
    span += (b - 1) * s0;
  }
  if (static_cast<std::size_t>(span) >
      std::numeric_limits<std::size_t>::max() / 2) {
    return false;
  }
  o_bytes = static_cast<std::size_t>(span) * 2;
  return true;
}

inline bool hygon_gdr_disjoint_range(const void* a_ptr, std::size_t a_bytes,
                                     const void* b_ptr, std::size_t b_bytes) {
  const auto a = reinterpret_cast<std::uintptr_t>(a_ptr);
  const auto b = reinterpret_cast<std::uintptr_t>(b_ptr);
  if (!a || !b || !a_bytes || !b_bytes) {
    return true;
  }
  return a <= b ? (b - a) >= a_bytes : (a - b) >= b_bytes;
}

inline bool hygon_gdr_disjoint_outputs(const Tensor& state, const Tensor& out,
                                       const Tensor& init_idx,
                                       const Tensor& final_idx) {
  if (state.numel() > std::numeric_limits<std::size_t>::max() / 2) {
    return false;
  }
  std::size_t o_bytes = 0;
  if (!hygon_gdr_out_span_bytes(out, o_bytes)) {
    return false;
  }
  const std::size_t b_req = init_idx.numel();
  if (b_req > std::numeric_limits<std::size_t>::max() / sizeof(int32_t)) {
    return false;
  }
  const std::size_t s_bytes = state.numel() * 2;
  const std::size_t idx_bytes = b_req * sizeof(int32_t);
  return hygon_gdr_disjoint_range(state.data(), s_bytes, out.data(), o_bytes) &&
         hygon_gdr_disjoint_range(state.data(), s_bytes, init_idx.data(),
                                  idx_bytes) &&
         hygon_gdr_disjoint_range(state.data(), s_bytes, final_idx.data(),
                                  idx_bytes) &&
         hygon_gdr_disjoint_range(out.data(), o_bytes, init_idx.data(),
                                  idx_bytes) &&
         hygon_gdr_disjoint_range(out.data(), o_bytes, final_idx.data(),
                                  idx_bytes);
}

inline void hygon_gdr_check_slot_conflicts(void* stream, const Tensor& init_idx,
                                           const Tensor& final_idx,
                                           int64_t pool_size) {
  const std::size_t n = init_idx.numel();
  if (n <= 1) {
    return;
  }
  const bool same_idx = init_idx.data() == final_idx.data();
  std::vector<int32_t> reads(n);
  std::vector<int32_t> writes(same_idx ? 0 : n);
  const std::size_t bytes = n * sizeof(int32_t);
  auto queue = static_cast<hipStream_t>(stream);
  hipError_t copy_status = hipMemcpyAsync(reads.data(), init_idx.data(), bytes,
                                          hipMemcpyDeviceToHost, queue);
  if (!same_idx && copy_status == hipSuccess) {
    copy_status = hipMemcpyAsync(writes.data(), final_idx.data(), bytes,
                                 hipMemcpyDeviceToHost, queue);
  }
  const hipError_t sync_status = hipStreamSynchronize(queue);
  if (sync_status != hipSuccess || copy_status != hipSuccess) {
    throw std::runtime_error(
        "Failed to read Hygon recurrent delta state indices");
  }
  const auto& write_slots = same_idx ? reads : writes;
  auto is_valid = [&](int32_t slot) {
    return slot >= 0 && static_cast<int64_t>(slot) < pool_size;
  };
  for (std::size_t i = 0; i < n; ++i) {
    if (!is_valid(reads[i]) || !is_valid(write_slots[i])) {
      continue;
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (!is_valid(reads[j]) || !is_valid(write_slots[j])) {
        continue;
      }
      if (write_slots[i] == write_slots[j] || write_slots[i] == reads[j] ||
          write_slots[j] == reads[i]) {
        throw std::invalid_argument(
            "Cross-request recurrent state write conflict");
      }
    }
  }
}

}  // namespace detail

template <>
class Operator<RecurrentGatedDeltaRule, Device::Type::kHygon, 9>
    : public triton_aot::RecurrentGatedDeltaRuleDispatch<
          detail::HygonRecurrentGatedDeltaRuleBackend> {
 public:
  using RecurrentGatedDeltaRuleDispatch::RecurrentGatedDeltaRuleDispatch;
  using RecurrentGatedDeltaRuleDispatch::operator();

  bool capture_safe() const override { return B_ <= 1; }

  static bool supports(const Tensor q, const Tensor k, const Tensor v,
                       const Tensor g, const Tensor beta, Tensor initial_state,
                       const std::optional<Tensor> initial_state_indices,
                       const std::optional<Tensor> final_state_indices,
                       Tensor out, std::optional<Tensor> final_state,
                       bool use_qk_l2norm) {
    constexpr auto kMaxI64 =
        static_cast<std::size_t>(std::numeric_limits<int64_t>::max());
    if (q.ndim() != 4 || q.size(0) == 0 || q.size(2) == 0 ||
        q.size(0) > kMaxI64 || k.shape() != q.shape() || v.ndim() != 4 ||
        v.size(0) != q.size(0) || v.size(1) != q.size(1) || v.size(2) == 0 ||
        v.size(2) > kMaxI64 || v.size(2) % q.size(2) != 0 ||
        out.shape() != v.shape() ||
        g.shape() != Tensor::Shape{q.size(0), q.size(1), v.size(2)} ||
        beta.shape() != g.shape() || initial_state.ndim() != 4 ||
        initial_state.size(0) == 0 || initial_state.size(0) > kMaxI64 ||
        initial_state.size(1) != v.size(2) ||
        initial_state.size(2) != v.size(3) ||
        initial_state.size(3) != q.size(3)) {
      return false;
    }
    if (q.strides().size() != 4 || k.strides().size() != 4 ||
        v.strides().size() != 4 || g.strides().size() != 3 ||
        beta.strides().size() != 3 || out.strides().size() != 4 ||
        q.strides()[0] < 0 || q.strides()[2] < 0 || k.strides()[0] < 0 ||
        k.strides()[2] < 0 || v.strides()[0] < 0 || v.strides()[2] < 0 ||
        g.strides()[0] < 0 || g.strides()[2] < 0 || beta.strides()[0] < 0 ||
        beta.strides()[2] < 0) {
      return false;
    }
    if (!initial_state_indices || !final_state_indices ||
        initial_state_indices->device() != q.device() ||
        final_state_indices->device() != q.device() ||
        initial_state_indices->shape() != Tensor::Shape{q.size(0)} ||
        final_state_indices->shape() != Tensor::Shape{q.size(0)}) {
      return false;
    }
    constexpr uint64_t kMaxGrid = std::numeric_limits<unsigned>::max();
    const uint64_t b_req = static_cast<uint64_t>(q.size(0));
    const uint64_t hv = static_cast<uint64_t>(v.size(2));
    if (b_req > kMaxGrid / 8ULL || hv > (kMaxGrid / 8ULL) / b_req) {
      return false;
    }
    if (!RecurrentGatedDeltaRuleDispatch::supports(
            q, k, v, g, beta, initial_state, initial_state_indices,
            final_state_indices, out, final_state, use_qk_l2norm)) {
      return false;
    }
    return detail::hygon_gdr_non_overlapping_4d(out) &&
           detail::hygon_gdr_disjoint_outputs(initial_state, out,
                                              *initial_state_indices,
                                              *final_state_indices);
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor g, const Tensor beta, Tensor initial_state,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_state,
                  bool use_qk_l2norm) const override {
    if (!q.data() || !k.data() || !v.data() || !g.data() || !beta.data() ||
        !initial_state.data() || !out.data() || !initial_state_indices ||
        !initial_state_indices->data() || !final_state_indices ||
        !final_state_indices->data() ||
        !supports(q, k, v, g, beta, initial_state, initial_state_indices,
                  final_state_indices, out, final_state, use_qk_l2norm)) {
      throw std::invalid_argument("Invalid Hygon recurrent delta invocation");
    }

    const int64_t pool_size = triton_aot::dim(initial_state, 0);
    detail::hygon_gdr_check_slot_conflicts(stream_, *initial_state_indices,
                                           *final_state_indices, pool_size);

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

    const uint64_t grid =
        static_cast<uint64_t>(b_req) * static_cast<uint64_t>(hv) * 8ULL;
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
         Arg{&use_l2},
         Arg{&pool_size}});
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_HYGON_OPS_RECURRENT_GATED_DELTA_RULE_H_
