#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_WITH_KVCACHE_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_WITH_KVCACHE_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "iluvatar_kernels.hpp"
#include "ninetoothed/ops/flash_attn_with_kvcache/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarFlashAttnWithKvcacheBackend {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  static constexpr bool kEnableVisionHd72 = true;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr auto kSplit4Bf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_decode_split_hd256_s4_bf16;
  static constexpr auto kSplit4Fp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_decode_split_hd256_s4_fp16;
  static constexpr auto kSplit8Bf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_decode_split_hd256_s8_bf16;
  static constexpr auto kSplit8Fp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_decode_split_hd256_s8_fp16;
  static constexpr auto kSplit16Bf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_decode_split_hd256_s16_bf16;
  static constexpr auto kSplit16Fp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_decode_split_hd256_s16_fp16;
  static constexpr auto kMerge4Bf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_decode_merge_hd256_s4_bf16;
  static constexpr auto kMerge4Fp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_decode_merge_hd256_s4_fp16;
  static constexpr auto kMerge8Bf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_decode_merge_hd256_s8_bf16;
  static constexpr auto kMerge8Fp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_decode_merge_hd256_s8_fp16;
  static constexpr auto kMerge16Bf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_decode_merge_hd256_s16_bf16;
  static constexpr auto kMerge16Fp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_decode_merge_hd256_s16_fp16;
  static constexpr auto kVisionHd128Bf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_vision_dense_hd128_bf16;
  static constexpr auto kVisionHd128Fp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_vision_dense_hd128_fp16;

  static int64_t split_count(int64_t batch, int64_t bound, int64_t) {
    if (batch <= 4) {
      return 16;
    }
    return (bound > 0 && bound < 256) ? 4 : 8;
  }

  static void* scratch(void* stream, std::size_t bytes) {
    return ::ninetoothed::iluvatar::iluvatar_scratch(stream, bytes);
  }
};

}  // namespace detail

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kIluvatar, 9>
    : public triton_aot::FlashAttnWithKvcacheDispatch<
          detail::IluvatarFlashAttnWithKvcacheBackend> {
 public:
  using FlashAttnWithKvcacheDispatch::FlashAttnWithKvcacheDispatch;
  using FlashAttnWithKvcacheDispatch::supports;

  static bool supports(const Config& config, const Tensor q, Tensor k_cache,
                       Tensor v_cache, const std::optional<Tensor> k,
                       const std::optional<Tensor> v,
                       const std::optional<Tensor> rotary_cos,
                       const std::optional<Tensor> rotary_sin,
                       const std::optional<Tensor> cache_seqlens,
                       const std::optional<Tensor> cache_batch_idx,
                       const std::optional<Tensor> cache_leftpad,
                       const std::optional<Tensor> block_table,
                       const std::optional<Tensor> alibi_slopes,
                       const std::optional<double> softmax_scale,
                       const bool causal,
                       const std::vector<int64_t> window_size,
                       const double softcap, const bool rotary_interleaved,
                       const int64_t num_splits, const bool return_softmax_lse,
                       Tensor out, std::optional<Tensor> softmax_lse) {
    if (!FlashAttnWithKvcacheDispatch::supports(
            config, q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
            cache_seqlens, cache_batch_idx, cache_leftpad, block_table,
            alibi_slopes, softmax_scale, causal, window_size, softcap,
            rotary_interleaved, num_splits, return_softmax_lse, out,
            softmax_lse)) {
      return false;
    }
    if (!block_table) {
      return true;
    }
    const auto aligned_64 = [](const Tensor& t) {
      return (reinterpret_cast<std::uintptr_t>(t.data()) % 64) == 0;
    };
    return k_cache.stride(0) == 65536 && k_cache.stride(1) == 256 &&
           k_cache.stride(2) == 256 && v_cache.stride(0) == 65536 &&
           v_cache.stride(1) == 256 && v_cache.stride(2) == 256 &&
           aligned_64(k_cache) && aligned_64(v_cache);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_WITH_KVCACHE_H_
