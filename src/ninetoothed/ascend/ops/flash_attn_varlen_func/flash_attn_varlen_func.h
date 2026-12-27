#ifndef INFINI_OPS_NINETOOTHED_ASCEND_FLASH_ATTN_VARLEN_FUNC_H_
#define INFINI_OPS_NINETOOTHED_ASCEND_FLASH_ATTN_VARLEN_FUNC_H_

#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "base/flash_attn_varlen_func.h"
#include "data_type.h"
#include "infini_ops_ninetoothed_ascend.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kAscend, 9>
    : public FlashAttnVarlenFunc {
 public:
  using FlashAttnVarlenFunc::FlashAttnVarlenFunc;
  using FlashAttnVarlenFunc::operator();

  static bool supports(const Tensor q, const Tensor k, const Tensor v,
                       const Tensor cu_seqlens_q, const Tensor cu_seqlens_k,
                       const int64_t max_seqlen_q, const int64_t max_seqlen_k,
                       Tensor out) {
    return supports(q, k, v, cu_seqlens_q, cu_seqlens_k, std::nullopt,
                    std::nullopt, max_seqlen_q, max_seqlen_k, 0.0, std::nullopt,
                    false, {-1, -1}, 0.0, false, false, out, std::nullopt,
                    std::nullopt);
  }

  // Zero-sync AscendC short causal paged prefill; eliminates ACLNN
  // `FusedInferAttentionScoreV4` workspace query and `AsStrided` copy overhead.
  static bool supports(
      const Tensor q, const Tensor k, const Tensor v, const Tensor cu_seqlens_q,
      const Tensor cu_seqlens_k, const std::optional<Tensor> alibi_slopes,
      const std::optional<Tensor> block_table, const int64_t max_seqlen_q,
      const int64_t max_seqlen_k, const double dropout_p,
      const std::optional<double> softmax_scale, const bool causal,
      const std::vector<int64_t> window_size, const double softcap,
      const bool deterministic, const bool return_attn_probs, Tensor out,
      std::optional<Tensor> softmax_lse, std::optional<Tensor> s_dmask) {
    if (!FlashAttnVarlenFunc::supports(
            q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes, block_table,
            max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale, causal,
            window_size, softcap, deterministic, return_attn_probs, out,
            softmax_lse, s_dmask)) {
      return false;
    }
    if (!causal || !block_table.has_value() || alibi_slopes.has_value() ||
        return_attn_probs || softmax_lse.has_value() || s_dmask.has_value() ||
        window_size != std::vector<int64_t>{-1, -1}) {
      return false;
    }
    const auto dt = q.dtype();
    if (dt != DataType::kBFloat16 && dt != DataType::kFloat16) {
      return false;
    }
    if (k.shape() != v.shape() || !k.IsContiguous() || !v.IsContiguous()) {
      return false;
    }
    const int64_t head_dim = static_cast<int64_t>(q.size(2));
    if (head_dim != 64 && head_dim != 128) {
      return false;
    }
    const int64_t batch_size = static_cast<int64_t>(cu_seqlens_q.size(0)) - 1;
    const int64_t total_q = static_cast<int64_t>(q.size(0));
    const int64_t num_blocks = static_cast<int64_t>(k.size(0));
    const int64_t page_size = static_cast<int64_t>(k.size(1));
    const int64_t num_kv_heads = static_cast<int64_t>(k.size(2));
    const int64_t max_blocks = static_cast<int64_t>(block_table->size(1));
    // AscendC `DataCopyParams::srcStride` is `uint16_t` in 32-byte blocks
    // (16 fp16/bf16 elements per block). Reject strides whose aligned-path
    // `kv_gap` would exceed `UINT16_MAX` (65535).
    const int64_t d_blocks = head_dim / 16;
    if (num_kv_heads <= 0 || (num_kv_heads - 1) > (65535 / d_blocks)) {
      return false;
    }
    // Short single/small-batch causal paged prefill (`total_q <= 32`):
    // note that `InfiniLM` passes `max_seqlen_k = block_width * page_size`, so
    // we gate on `total_q`/`max_seqlen_q` and let the kernel handle any
    // `k_len`.
    if (batch_size <= 0 || batch_size > 64 || total_q <= 0 || total_q > 32 ||
        max_seqlen_q <= 0 || max_seqlen_q > 32 || max_seqlen_k <= 0 ||
        num_blocks <= 0 || page_size < 64 || max_blocks <= 0) {
      return false;
    }
    return true;
  }

  bool capture_safe() const override { return true; }

  void operator()(
      const Tensor q, const Tensor k, const Tensor v, const Tensor cu_seqlens_q,
      const Tensor cu_seqlens_k, const std::optional<Tensor> /*alibi_slopes*/,
      const std::optional<Tensor> block_table, const int64_t /*max_seqlen_q*/,
      const int64_t /*max_seqlen_k*/, const double /*dropout_p*/,
      const std::optional<double> softmax_scale, const bool /*causal*/,
      const std::vector<int64_t> /*window_size*/, const double /*softcap*/,
      const bool /*deterministic*/, const bool /*return_attn_probs*/,
      Tensor out, std::optional<Tensor> /*softmax_lse*/,
      std::optional<Tensor> /*s_dmask*/) const override {
    if (!block_table.has_value()) {
      throw std::invalid_argument(
          "NineToothed Ascend FlashAttnVarlenFunc requires block_table");
    }
    const int64_t batch_size = static_cast<int64_t>(cu_seqlens_q.size(0)) - 1;
    const int64_t total_q = static_cast<int64_t>(q.size(0));
    const int64_t num_heads = static_cast<int64_t>(q.size(1));
    const int64_t num_blocks = static_cast<int64_t>(k.size(0));
    const int64_t num_kv_heads = static_cast<int64_t>(k.size(2));
    const int64_t head_dim = static_cast<int64_t>(q.size(2));
    const int64_t page_size = static_cast<int64_t>(k.size(1));
    const int64_t max_blocks = static_cast<int64_t>(block_table->size(1));
    if (batch_size <= 0 || batch_size > 64 || total_q <= 0 || total_q > 32 ||
        num_heads <= 0 || num_kv_heads <= 0 ||
        (head_dim != 64 && head_dim != 128) || num_blocks <= 0 ||
        page_size < 64 || max_blocks <= 0 ||
        (num_kv_heads - 1) > (65535 / (head_dim / 16))) {
      throw std::invalid_argument(
          "NineToothed Ascend FlashAttnVarlenFunc shape exceeds kernel bounds");
    }
    const float scale = static_cast<float>(
        softmax_scale.value_or(1.0 / std::sqrt(static_cast<double>(head_dim))));
    const auto launch = q.dtype() == DataType::kFloat16
                            ? launch_nt_ascend_varlen_prefill_fp16
                            : launch_nt_ascend_varlen_prefill_bf16;
    const int status = launch(
        reinterpret_cast<int64_t>(q.data()),
        reinterpret_cast<int64_t>(k.data()),
        reinterpret_cast<int64_t>(v.data()),
        reinterpret_cast<int64_t>(cu_seqlens_q.data()),
        reinterpret_cast<int64_t>(cu_seqlens_k.data()),
        reinterpret_cast<int64_t>(block_table->data()),
        reinterpret_cast<int64_t>(out.data()), batch_size, total_q, num_heads,
        num_kv_heads, head_dim, num_blocks, page_size, max_blocks,
        static_cast<int64_t>(q.stride(0)), static_cast<int64_t>(q.stride(1)),
        static_cast<int64_t>(out.stride(0)),
        static_cast<int64_t>(out.stride(1)), scale,
        static_cast<aclrtStream>(stream_));
    if (status != 0) {
      throw std::runtime_error(
          "NineToothed Ascend FlashAttnVarlenFunc launch failed");
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ASCEND_FLASH_ATTN_VARLEN_FUNC_H_
