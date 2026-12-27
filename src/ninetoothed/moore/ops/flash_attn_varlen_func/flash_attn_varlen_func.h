#ifndef INFINI_OPS_NINETOOTHED_MOORE_OPS_FLASH_ATTN_VARLEN_FUNC_FLASH_ATTN_VARLEN_FUNC_H_
#define INFINI_OPS_NINETOOTHED_MOORE_OPS_FLASH_ATTN_VARLEN_FUNC_FLASH_ATTN_VARLEN_FUNC_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "moore_kernels.hpp"
#include "ninetoothed/ops/flash_attn_varlen_func/dispatch.h"

namespace infini::ops {

namespace detail {

struct MooreFlashAttnVarlenFuncTraits {
  static constexpr Device::Type kDevice = Device::Type::kMoore;
  using View = ::ninetoothed::moore::View;
  static constexpr bool kAllowKv2 = false;
  static constexpr int64_t kQTile = 128;
  static constexpr int64_t kTilesPerPage = 8;
  static constexpr int64_t kMinTokens = 128;
  static constexpr int64_t kMinMaxSeqlenQ = 128;
  static constexpr bool kStrictQStride = false;
  static constexpr bool kStrictChecks = true;

  static ninetoothed::TritonKernelFn<View> bf16(int64_t) {
    return ::ninetoothed::moore::nt_moore_paged_prefill_bf16;
  }
  static ninetoothed::TritonKernelFn<View> fp16(int64_t) {
    return ::ninetoothed::moore::nt_moore_paged_prefill_fp16;
  }
};

}  // namespace detail

template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kMoore, 9>
    : public ninetoothed::FlashAttnVarlenFuncDispatch<
          detail::MooreFlashAttnVarlenFuncTraits> {
 public:
  using Base = ninetoothed::FlashAttnVarlenFuncDispatch<
      detail::MooreFlashAttnVarlenFuncTraits>;
  using Base::Base;
  using Base::operator();

  static bool supports(
      const Tensor q, const Tensor k, const Tensor v, const Tensor cu_seqlens_q,
      const Tensor cu_seqlens_k, const std::optional<Tensor> alibi_slopes,
      const std::optional<Tensor> block_table, const int64_t max_seqlen_q,
      const int64_t max_seqlen_k, const double dropout_p,
      const std::optional<double> softmax_scale, const bool causal,
      const std::vector<int64_t> window_size, const double softcap,
      const bool deterministic, const bool return_attn_probs, Tensor out,
      std::optional<Tensor> softmax_lse, std::optional<Tensor> s_dmask) {
    // Reject short per-request batched prefill (e.g. B=16, I=32): q_tile=128
    // spans 4 requests and loops across empty KV pages proportionally to
    // table_pitch (+22.5 ms/page).
    if (block_table &&
        ninetoothed::dim(q, 0) <
            ninetoothed::dim(*block_table, 0) *
                detail::MooreFlashAttnVarlenFuncTraits::kQTile) {
      return false;
    }
    return Base::supports(q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes,
                          block_table, max_seqlen_q, max_seqlen_k, dropout_p,
                          softmax_scale, causal, window_size, softcap,
                          deterministic, return_attn_probs, out, softmax_lse,
                          s_dmask);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_MOORE_OPS_FLASH_ATTN_VARLEN_FUNC_FLASH_ATTN_VARLEN_FUNC_H_
