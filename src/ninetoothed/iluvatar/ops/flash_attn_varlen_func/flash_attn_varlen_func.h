#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_VARLEN_FUNC_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_VARLEN_FUNC_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "iluvatar_kernels.hpp"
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
      const Tensor q, const Tensor k, const Tensor v,
      const Tensor cu_seqlens_q, const Tensor cu_seqlens_k,
      const std::optional<Tensor> alibi_slopes,
      const std::optional<Tensor> block_table, const int64_t max_seqlen_q,
      const int64_t max_seqlen_k, const double dropout_p,
      const std::optional<double> softmax_scale, const bool causal,
      const std::vector<int64_t> window_size, const double softcap,
      const bool deterministic, const bool return_attn_probs, Tensor out,
      std::optional<Tensor> softmax_lse, std::optional<Tensor> s_dmask) {
    if (!FlashAttnVarlenFuncDispatch::supports(
            q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes, block_table,
            max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale, causal,
            window_size, softcap, deterministic, return_attn_probs, out,
            softmax_lse, s_dmask)) {
      return false;
    }
    const auto aligned_64 = [](const Tensor& t) {
      return (reinterpret_cast<std::uintptr_t>(t.data()) % 64) == 0;
    };
    return k.stride(0) == 65536 && k.stride(1) == 256 && k.stride(2) == 256 &&
           v.stride(0) == 65536 && v.stride(1) == 256 && v.stride(2) == 256 &&
           aligned_64(k) && aligned_64(v);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_VARLEN_FUNC_H_
