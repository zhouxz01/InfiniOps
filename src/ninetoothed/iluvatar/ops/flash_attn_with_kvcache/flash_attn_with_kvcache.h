#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_WITH_KVCACHE_FLASH_ATTN_WITH_KVCACHE_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_WITH_KVCACHE_FLASH_ATTN_WITH_KVCACHE_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "iluvatar_kernels.hpp"
#include "ninetoothed/iluvatar/checked_indices.hpp"
#include "ninetoothed/ops/flash_attn_with_kvcache/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarFlashAttnWithKvcacheTraits {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr const char* kName = "iluvatar";
  static constexpr bool kAllowKv2 = true;
  static constexpr bool kCheckDecodeAligned16 = false;
  static constexpr bool kCheckDecodeInt32 = true;
  static constexpr bool kCheckBoundFitsTable = true;
  static constexpr ninetoothed::VisionAttnMode kVisionMode =
      ninetoothed::VisionAttnMode::kDeclarative64;

  static bool decode_bound_ok(int64_t, int64_t bound, int64_t) {
    return bound == 0 || bound >= 32;
  }

  static int64_t select_splits(int64_t batch, int64_t bound,
                               int64_t table_pitch) {
    if (batch <= 4) {
      const int64_t eff_bound = (bound > 0) ? bound : table_pitch * 256;
      return (eff_bound >= 512) ? 16 : 4;
    }
    return 4;
  }

  static float* scratch(void* stream, std::size_t needed_floats) {
    return static_cast<float*>(::ninetoothed::iluvatar::iluvatar_scratch(
        stream, needed_floats * sizeof(float)));
  }

  static ninetoothed::TritonKernelFn<View> split_bf16(int64_t kv_heads,
                                                      int64_t splits) {
    const bool s16 = (splits == 16);
    if (kv_heads == 2) {
      return s16 ? ::ninetoothed::iluvatar::
                       nt_iluvatar_decode_split_kv2_s16_bf16
                 : ::ninetoothed::iluvatar::
                       nt_iluvatar_decode_split_kv2_s4_bf16;
    }
    return s16 ? ::ninetoothed::iluvatar::nt_iluvatar_decode_split_kv4_s16_bf16
               : ::ninetoothed::iluvatar::nt_iluvatar_decode_split_kv4_s4_bf16;
  }
  static ninetoothed::TritonKernelFn<View> split_fp16(int64_t kv_heads,
                                                      int64_t splits) {
    const bool s16 = (splits == 16);
    if (kv_heads == 2) {
      return s16 ? ::ninetoothed::iluvatar::
                       nt_iluvatar_decode_split_kv2_s16_fp16
                 : ::ninetoothed::iluvatar::
                       nt_iluvatar_decode_split_kv2_s4_fp16;
    }
    return s16 ? ::ninetoothed::iluvatar::nt_iluvatar_decode_split_kv4_s16_fp16
               : ::ninetoothed::iluvatar::nt_iluvatar_decode_split_kv4_s4_fp16;
  }
  static ninetoothed::TritonKernelFn<View> merge_bf16(int64_t splits) {
    return (splits == 16)
               ? ::ninetoothed::iluvatar::nt_iluvatar_decode_merge_s16_bf16
               : ::ninetoothed::iluvatar::nt_iluvatar_decode_merge_s4_bf16;
  }
  static ninetoothed::TritonKernelFn<View> merge_fp16(int64_t splits) {
    return (splits == 16)
               ? ::ninetoothed::iluvatar::nt_iluvatar_decode_merge_s16_fp16
               : ::ninetoothed::iluvatar::nt_iluvatar_decode_merge_s4_fp16;
  }
  static ninetoothed::TritonKernelFn<View> vision_bf16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_vision_bf16;
  }
  static ninetoothed::TritonKernelFn<View> vision_fp16() {
    return ::ninetoothed::iluvatar::nt_iluvatar_vision_fp16;
  }
};

}  // namespace detail

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kIluvatar, 9>
    : public ninetoothed::FlashAttnWithKvcacheDispatch<
          detail::IluvatarFlashAttnWithKvcacheTraits> {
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
    if (block_table && block_table->ndim() == 2 &&
        (block_table->size(1) == 0 || block_table->size(1) > INT64_MAX / 256 ||
         FlashAttnWithKvcacheConfig::BoundFrom(config) >
             static_cast<int64_t>(block_table->size(1)) * 256)) {
      throw std::invalid_argument("Insufficient decode page table capacity");
    }
    return FlashAttnWithKvcacheDispatch::supports(
        config, q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
        cache_seqlens, cache_batch_idx, cache_leftpad, block_table,
        alibi_slopes, softmax_scale, causal, window_size, softcap,
        rotary_interleaved, num_splits, return_softmax_lse, out, softmax_lse);
  }

  void operator()(const Tensor q, Tensor k_cache, Tensor v_cache,
                  const std::optional<Tensor> k, const std::optional<Tensor> v,
                  const std::optional<Tensor> rotary_cos,
                  const std::optional<Tensor> rotary_sin,
                  const std::optional<Tensor> cache_seqlens,
                  const std::optional<Tensor> cache_batch_idx,
                  const std::optional<Tensor> cache_leftpad,
                  const std::optional<Tensor> block_table,
                  const std::optional<Tensor> alibi_slopes,
                  const std::optional<double> softmax_scale, const bool causal,
                  const std::vector<int64_t> window_size, const double softcap,
                  const bool rotary_interleaved, const int64_t num_splits,
                  const bool return_softmax_lse, Tensor out,
                  std::optional<Tensor> softmax_lse) const override {
    const Config defaults;
    const Config& config = config_ptr_ ? *config_ptr_ : defaults;
    if (!q.data() || !k_cache.data() || !v_cache.data() || !out.data() ||
        !supports(config, q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
                  cache_seqlens, cache_batch_idx, cache_leftpad, block_table,
                  alibi_slopes, softmax_scale, causal, window_size, softcap,
                  rotary_interleaved, num_splits, return_softmax_lse, out,
                  softmax_lse)) {
      throw std::invalid_argument("Invalid Iluvatar attention invocation");
    }
    if (block_table) {
      const auto [lengths, pages] =
          iluvatar::read_indices(stream_, *cache_seqlens, *block_table);
      const auto pitch = block_table->size(1);
      const auto bound = FlashAttnWithKvcacheConfig::BoundFrom(config);
      for (std::size_t i = 0; i < lengths.size(); ++i) {
        iluvatar::check_pages(pages.data() + i * pitch, pitch, k_cache.size(0),
                              lengths[i], bound);
      }
    }
    FlashAttnWithKvcacheDispatch::operator()(
        q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,
        cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
        softmax_scale, causal, window_size, softcap, rotary_interleaved,
        num_splits, return_softmax_lse, out, softmax_lse);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_FLASH_ATTN_WITH_KVCACHE_FLASH_ATTN_WITH_KVCACHE_H_
