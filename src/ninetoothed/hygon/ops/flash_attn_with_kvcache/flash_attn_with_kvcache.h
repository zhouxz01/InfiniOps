#ifndef INFINI_OPS_NINETOOTHED_HYGON_OPS_FLASH_ATTN_WITH_KVCACHE_H_
#define INFINI_OPS_NINETOOTHED_HYGON_OPS_FLASH_ATTN_WITH_KVCACHE_H_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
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
    constexpr auto kMaxI64 =
        static_cast<std::size_t>(std::numeric_limits<int64_t>::max());
    if (!block_table || !cache_seqlens || !causal) {
      return false;
    }
    if (q.ndim() != 4 || k_cache.ndim() != 4 || v_cache.ndim() != 4 ||
        out.ndim() != 4 || q.strides().size() != 4 ||
        k_cache.strides().size() != 4 || v_cache.strides().size() != 4 ||
        out.strides().size() != 4) {
      return false;
    }
    if (k_cache.size(0) == 0 || k_cache.size(0) > kMaxI64 ||
        k_cache.size(2) == 0 || k_cache.size(2) > kMaxI64 || out.size(0) == 0 ||
        out.size(0) > kMaxI64 || out.size(2) == 0 || out.size(2) > kMaxI64) {
      return false;
    }
    if (block_table->ndim() != 2 || block_table->size(1) == 0 ||
        block_table->size(1) > kMaxI64 / 256) {
      return false;
    }
    if (q.stride(0) < 0 || q.stride(2) < 0 || k_cache.stride(0) < 0 ||
        k_cache.stride(1) < 0 || k_cache.stride(2) < 0 ||
        v_cache.stride(0) < 0 || v_cache.stride(1) < 0 ||
        v_cache.stride(2) < 0 || out.stride(0) < 0 || out.stride(2) < 0 ||
        out.stride(3) != 1) {
      return false;
    }
    const int64_t batch = triton_aot::dim(out, 0);
    const int64_t num_heads = triton_aot::dim(out, 2);
    if (!FlashAttnWithKvcacheDispatch::supports(
            config, q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
            cache_seqlens, cache_batch_idx, cache_leftpad, block_table,
            alibi_slopes, softmax_scale, causal, window_size, softcap,
            rotary_interleaved, num_splits, return_softmax_lse, out,
            softmax_lse)) {
      return false;
    }
    const auto span_fits = [](const Tensor& t, bool disjoint) {
      int64_t span = 256;
      for (int axis = 2; axis >= 0; --axis) {
        const int64_t extent = triton_aot::dim(t, axis);
        if (extent == 1) continue;
        const int64_t stride = t.stride(axis);
        if ((disjoint && stride < span) ||
            (stride > 0 &&
             extent - 1 >
                 (std::numeric_limits<int64_t>::max() - span) / stride)) {
          return false;
        }
        span += (extent - 1) * stride;
      }
      return true;
    };
    if (!span_fits(out, true) || !span_fits(q, false) ||
        !span_fits(k_cache, false) || !span_fits(v_cache, false) ||
        out.size(0) > kMaxI64 / block_table->size(1)) {
      return false;
    }
    const int64_t num_kv_heads = triton_aot::dim(k_cache, 2);
    const int64_t group_ratio = num_heads / num_kv_heads;
    const int64_t table_pitch = triton_aot::dim(*block_table, 1);
    const int64_t bound =
        static_cast<int64_t>(FlashAttnWithKvcacheConfig::BoundFrom(config));
    const int64_t split_count =
        detail::HygonFlashAttnWithKvcacheBackend::split_count(batch, bound,
                                                              table_pitch);
    constexpr uint64_t kMaxGrid = std::numeric_limits<unsigned>::max();
    if (static_cast<uint64_t>(batch) >
        kMaxGrid / static_cast<uint64_t>(num_heads)) {
      return false;
    }
    const uint64_t batch_kv =
        static_cast<uint64_t>(batch) * static_cast<uint64_t>(num_kv_heads);
    if (batch_kv > kMaxGrid / static_cast<uint64_t>(split_count)) {
      return false;
    }
    const uint64_t programs = batch_kv * static_cast<uint64_t>(split_count);
    const std::size_t per_program_bytes =
        static_cast<std::size_t>(group_ratio) * 257 * sizeof(float);
    if (programs >
        (std::numeric_limits<std::size_t>::max() - 512) / per_program_bytes) {
      return false;
    }
    return true;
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
        !block_table || !block_table->data() || !cache_seqlens ||
        !cache_seqlens->data() ||
        !supports(config, q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
                  cache_seqlens, cache_batch_idx, cache_leftpad, block_table,
                  alibi_slopes, softmax_scale, causal, window_size, softcap,
                  rotary_interleaved, num_splits, return_softmax_lse, out,
                  softmax_lse)) {
      throw std::invalid_argument(
          "Invalid Hygon FlashAttnWithKvcache invocation");
    }

    using Backend = detail::HygonFlashAttnWithKvcacheBackend;
    using View = typename Backend::View;
    using Arg = triton_aot::TritonArg<View>;

    const int64_t batch = triton_aot::dim(q, 0);
    const int64_t num_heads = triton_aot::dim(q, 2);
    const int64_t num_kv_heads = triton_aot::dim(k_cache, 2);
    const int64_t group_ratio = num_heads / num_kv_heads;
    const int64_t table_pitch = triton_aot::dim(*block_table, 1);
    const int64_t num_blocks = triton_aot::dim(k_cache, 0);
    const int64_t bound =
        static_cast<int64_t>(FlashAttnWithKvcacheConfig::BoundFrom(config));
    const int64_t split_count = Backend::split_count(batch, bound, table_pitch);
    const uint64_t programs = static_cast<uint64_t>(batch) *
                              static_cast<uint64_t>(num_kv_heads) *
                              static_cast<uint64_t>(split_count);

    const std::size_t partial_bytes = triton_aot::align_up(
        static_cast<std::size_t>(programs) *
        static_cast<std::size_t>(group_ratio) * 256 * sizeof(float));
    const std::size_t lse_bytes = triton_aot::align_up(
        static_cast<std::size_t>(programs) *
        static_cast<std::size_t>(group_ratio) * sizeof(float));
    auto* base = static_cast<uint8_t*>(
        Backend::scratch(stream_, partial_bytes + lse_bytes));
    auto* partial = reinterpret_cast<float*>(base);
    auto* lse = reinterpret_cast<float*>(base + partial_bytes);

    const int64_t q_s0 = q.stride(0);
    const int64_t q_s2 = q.stride(2);
    const int64_t k_s0 = k_cache.stride(0);
    const int64_t k_s1 = k_cache.stride(1);
    const int64_t k_s2 = k_cache.stride(2);
    const int64_t v_s0 = v_cache.stride(0);
    const int64_t v_s1 = v_cache.stride(1);
    const int64_t v_s2 = v_cache.stride(2);
    const int64_t o_s0 = out.stride(0);
    const int64_t o_s2 = out.stride(2);
    const float scale =
        static_cast<float>(softmax_scale.value_or(1.0 / std::sqrt(256.0)));

    auto split_bf16 = Backend::kSplit4Bf16;
    auto split_fp16 = Backend::kSplit4Fp16;
    auto merge_bf16 = Backend::kMerge4Bf16;
    auto merge_fp16 = Backend::kMerge4Fp16;
    if (split_count == 16) {
      split_bf16 = Backend::kSplit16Bf16;
      split_fp16 = Backend::kSplit16Fp16;
      merge_bf16 = Backend::kMerge16Bf16;
      merge_fp16 = Backend::kMerge16Fp16;
    } else if (split_count == 8) {
      split_bf16 = Backend::kSplit8Bf16;
      split_fp16 = Backend::kSplit8Fp16;
      merge_bf16 = Backend::kMerge8Bf16;
      merge_fp16 = Backend::kMerge8Fp16;
    }

    triton_aot::launch_by_dtype<View>(
        split_bf16, split_fp16, q, programs, stream_,
        {triton_aot::ptr_arg<View>(q.data()),
         triton_aot::ptr_arg<View>(k_cache.data()),
         triton_aot::ptr_arg<View>(v_cache.data()),
         triton_aot::ptr_arg<View>(block_table->data()),
         triton_aot::ptr_arg<View>(cache_seqlens->data()),
         triton_aot::ptr_arg<View>(partial),
         triton_aot::ptr_arg<View>(lse),
         Arg{&table_pitch},
         Arg{&num_heads},
         Arg{&num_kv_heads},
         Arg{&q_s0},
         Arg{&q_s2},
         Arg{&k_s0},
         Arg{&k_s1},
         Arg{&k_s2},
         Arg{&v_s0},
         Arg{&v_s1},
         Arg{&v_s2},
         Arg{&scale},
         Arg{&num_blocks}});

    const uint64_t merge_grid =
        static_cast<uint64_t>(batch) * static_cast<uint64_t>(num_heads);
    triton_aot::launch_by_dtype<View>(
        merge_bf16, merge_fp16, q, merge_grid, stream_,
        {triton_aot::ptr_arg<View>(partial), triton_aot::ptr_arg<View>(lse),
         triton_aot::ptr_arg<View>(out.data()), Arg{&num_heads},
         Arg{&num_kv_heads}, Arg{&o_s0}, Arg{&o_s2}});
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_HYGON_OPS_FLASH_ATTN_WITH_KVCACHE_H_
