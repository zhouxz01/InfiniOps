#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_VARLEN_FUNC_FLASH_ATTN_VARLEN_FUNC_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_VARLEN_FUNC_FLASH_ATTN_VARLEN_FUNC_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "iluvatar_kernels.hpp"
#include "ninetoothed/iluvatar/checked_indices.hpp"
#include "ninetoothed/ops/flash_attn_varlen_func/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarFlashAttnVarlenFuncTraits {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr bool kAllowKv2 = true;
  static constexpr int64_t kQTile = 64;
  static constexpr int64_t kTilesPerPage = 4;
  static constexpr int64_t kMinTokens = 16;
  static constexpr int64_t kMinMaxSeqlenQ = 16;
  static constexpr bool kStrictQStride = true;
  static constexpr bool kStrictChecks = true;

  static ninetoothed::TritonKernelFn<View> bf16(int64_t kv_heads) {
    return (kv_heads == 2)
               ? ::ninetoothed::iluvatar::nt_iluvatar_prefill_kv2_bf16
               : ::ninetoothed::iluvatar::nt_iluvatar_prefill_kv4_bf16;
  }
  static ninetoothed::TritonKernelFn<View> fp16(int64_t kv_heads) {
    return (kv_heads == 2)
               ? ::ninetoothed::iluvatar::nt_iluvatar_prefill_kv2_fp16
               : ::ninetoothed::iluvatar::nt_iluvatar_prefill_kv4_fp16;
  }
};

}  // namespace detail

template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kIluvatar, 9>
    : public ninetoothed::FlashAttnVarlenFuncDispatch<
          detail::IluvatarFlashAttnVarlenFuncTraits> {
 public:
  using FlashAttnVarlenFuncDispatch::FlashAttnVarlenFuncDispatch;
  using FlashAttnVarlenFuncDispatch::operator();

  static bool supports(
      const Tensor q, const Tensor k, const Tensor v, const Tensor cu_seqlens_q,
      const Tensor cu_seqlens_k, const std::optional<Tensor> alibi_slopes,
      const std::optional<Tensor> block_table, const int64_t max_seqlen_q,
      const int64_t max_seqlen_k, const double dropout_p,
      const std::optional<double> softmax_scale, const bool causal,
      const std::vector<int64_t> window_size, const double softcap,
      const bool deterministic, const bool return_attn_probs, Tensor out,
      std::optional<Tensor> softmax_lse, std::optional<Tensor> s_dmask) {
    if (block_table && block_table->ndim() == 2 &&
        (block_table->size(1) == 0 || block_table->size(1) > INT64_MAX / 256 ||
         (max_seqlen_k > 0 && static_cast<uint64_t>((max_seqlen_k - 1) / 256) >=
                                  block_table->size(1)))) {
      throw std::invalid_argument("Insufficient prefill page table capacity");
    }
    return FlashAttnVarlenFuncDispatch::supports(
        q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes, block_table,
        max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale, causal,
        window_size, softcap, deterministic, return_attn_probs, out,
        softmax_lse, s_dmask);
  }

  bool capture_safe() const override { return false; }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor cu_seqlens_q, const Tensor cu_seqlens_k,
                  const std::optional<Tensor> alibi_slopes,
                  const std::optional<Tensor> block_table,
                  const int64_t max_seqlen_q, const int64_t max_seqlen_k,
                  const double dropout_p,
                  const std::optional<double> softmax_scale, const bool causal,
                  const std::vector<int64_t> window_size, const double softcap,
                  const bool deterministic, const bool return_attn_probs,
                  Tensor out, std::optional<Tensor> softmax_lse,
                  std::optional<Tensor> s_dmask) const override {
    if (!q.data() || !k.data() || !v.data() || !out.data() ||
        !supports(q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes,
                  block_table, max_seqlen_q, max_seqlen_k, dropout_p,
                  softmax_scale, causal, window_size, softcap, deterministic,
                  return_attn_probs, out, softmax_lse, s_dmask)) {
      throw std::invalid_argument("Invalid Iluvatar paged prefill invocation");
    }
    iluvatar::check_prefill(stream_, q, k, cu_seqlens_q, cu_seqlens_k,
                            *block_table, max_seqlen_q, max_seqlen_k);
    FlashAttnVarlenFuncDispatch::operator()(
        q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes, block_table,
        max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale, causal,
        window_size, softcap, deterministic, return_attn_probs, out,
        softmax_lse, s_dmask);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_VARLEN_FUNC_FLASH_ATTN_VARLEN_FUNC_H_
