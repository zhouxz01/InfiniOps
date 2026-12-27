#ifndef INFINI_OPS_NINETOOTHED_HYGON_OPS_FLASH_ATTN_WITH_KVCACHE_H_
#define INFINI_OPS_NINETOOTHED_HYGON_OPS_FLASH_ATTN_WITH_KVCACHE_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "hygon_kernels.hpp"
#include "ninetoothed/ops/flash_attn_with_kvcache/dispatch.h"

namespace infini::ops {

namespace detail {

struct HygonFlashAttnWithKvcacheBackend {
  static constexpr Device::Type kDevice = Device::Type::kHygon;
  static constexpr bool kEnableVisionHd72 = false;
  using View = ::ninetoothed::hygon::View;
  static constexpr auto kSplit4Bf16 =
      ::ninetoothed::hygon::nt_hygon_decode_split_hd256_s4_bf16;
  static constexpr auto kSplit4Fp16 =
      ::ninetoothed::hygon::nt_hygon_decode_split_hd256_s4_fp16;
  static constexpr auto kSplit8Bf16 =
      ::ninetoothed::hygon::nt_hygon_decode_split_hd256_s8_bf16;
  static constexpr auto kSplit8Fp16 =
      ::ninetoothed::hygon::nt_hygon_decode_split_hd256_s8_fp16;
  static constexpr auto kSplit16Bf16 =
      ::ninetoothed::hygon::nt_hygon_decode_split_hd256_s16_bf16;
  static constexpr auto kSplit16Fp16 =
      ::ninetoothed::hygon::nt_hygon_decode_split_hd256_s16_fp16;
  static constexpr auto kMerge4Bf16 =
      ::ninetoothed::hygon::nt_hygon_decode_merge_hd256_s4_bf16;
  static constexpr auto kMerge4Fp16 =
      ::ninetoothed::hygon::nt_hygon_decode_merge_hd256_s4_fp16;
  static constexpr auto kMerge8Bf16 =
      ::ninetoothed::hygon::nt_hygon_decode_merge_hd256_s8_bf16;
  static constexpr auto kMerge8Fp16 =
      ::ninetoothed::hygon::nt_hygon_decode_merge_hd256_s8_fp16;
  static constexpr auto kMerge16Bf16 =
      ::ninetoothed::hygon::nt_hygon_decode_merge_hd256_s16_bf16;
  static constexpr auto kMerge16Fp16 =
      ::ninetoothed::hygon::nt_hygon_decode_merge_hd256_s16_fp16;

  static int64_t split_count(int64_t batch, int64_t bound, int64_t) {
    if (batch <= 4) {
      return 16;
    }
    if (bound == 0 || bound >= 512) {
      return 8;
    }
    return 4;
  }

  static void* scratch(void* stream, std::size_t bytes) {
    return ::ninetoothed::hygon::hygon_scratch(stream, bytes);
  }
};

}  // namespace detail

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kHygon, 9>
    : public triton_aot::FlashAttnWithKvcacheDispatch<
          detail::HygonFlashAttnWithKvcacheBackend> {
 public:
  using FlashAttnWithKvcacheDispatch::FlashAttnWithKvcacheDispatch;
  using FlashAttnWithKvcacheDispatch::supports;
  using FlashAttnWithKvcacheDispatch::operator();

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
    const int64_t batch = triton_aot::dim(out, 0);
    const int64_t num_heads = triton_aot::dim(out, 2);
    const int64_t table_pitch = triton_aot::dim(*block_table, 1);
    if (table_pitch > std::numeric_limits<int64_t>::max() / 256) {
      return false;
    }
    if (num_heads > 1 && out.stride(2) < 256) {
      return false;
    }
    if (batch > 1) {
      const int64_t head_span =
          num_heads > 1 ? (num_heads - 1) * out.stride(2) + 256 : 256;
      if (out.stride(0) < head_span) {
        return false;
      }
    }
    return true;
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_HYGON_OPS_FLASH_ATTN_WITH_KVCACHE_H_
