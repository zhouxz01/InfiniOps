#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_VARLEN_FUNC_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_VARLEN_FUNC_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "iluvatar_kernels.hpp"
#include "native/cuda/iluvatar/ops/flash_attn_varlen_func/kernel.h"
#include "ninetoothed/iluvatar/checked_indices.hpp"
#include "ninetoothed/iluvatar/sme.hpp"
#include "ninetoothed/ops/flash_attn_varlen_func/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarFlashAttnVarlenFuncBackend {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr auto kKernelBf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_prefill_hd256_bf16;
  static constexpr auto kKernelFp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_prefill_hd256_fp16;
};

}  // namespace detail

template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kIluvatar, 9>
    : public triton_aot::FlashAttnVarlenFuncDispatch<
          detail::IluvatarFlashAttnVarlenFuncBackend> {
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
    if (!FlashAttnVarlenFuncDispatch::supports(
            q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes, block_table,
            max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale, causal,
            window_size, softcap, deterministic, return_attn_probs, out,
            softmax_lse, s_dmask)) {
      return false;
    }
    return k.size(2) == 1 && k.stride(0) == 65536 && k.stride(1) == 256 &&
           k.stride(2) == 256 && v.stride(0) == 65536 && v.stride(1) == 256 &&
           v.stride(2) == 256;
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
    if (!iluvatar::sme_aligned(k, v)) {
      return iluvatar::launch_native<FlashAttnVarlenFunc>(
          stream_, q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes,
          block_table, max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale,
          causal, window_size, softcap, deterministic, return_attn_probs, out,
          softmax_lse, s_dmask);
    }
    FlashAttnVarlenFuncDispatch::operator()(
        q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes, block_table,
        max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale, causal,
        window_size, softcap, deterministic, return_attn_probs, out,
        softmax_lse, s_dmask);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_VARLEN_FUNC_H_
