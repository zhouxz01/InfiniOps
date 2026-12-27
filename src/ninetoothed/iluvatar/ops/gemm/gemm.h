#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_GEMM_GEMM_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_GEMM_GEMM_H_

#include <cstdint>
#include <optional>

#include "base/gemm.h"
#include "iluvatar_kernels.hpp"
#include "native/cuda/iluvatar/ops/gemm/cublas.h"
#include "ninetoothed/iluvatar/sme.hpp"
#include "ninetoothed/triton_views.hpp"

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kIluvatar, 9> : public Gemm {
 public:
  using Gemm::Gemm;

  using Gemm::operator();

  static bool supports(const Config& config, const Tensor a, const Tensor b,
                       const std::optional<Tensor> c,
                       std::optional<float> /*alpha*/,
                       std::optional<float> beta, std::optional<int> trans_a,
                       std::optional<int> trans_b, Tensor y) {
    if (GemmConfig::PrecisionFrom(config) !=
        GemmConfig::Fp32Precision::DefaultFast) {
      return false;
    }
    if (c || (beta && *beta != 0.0f) || trans_a.value_or(0) != 0) {
      return false;
    }
    if (a.ndim() != 2 || b.ndim() != 2 || y.ndim() != 2 ||
        !ninetoothed::all_on_device(Device::Type::kIluvatar, a, b, y) ||
        !ninetoothed::all_same_dtype(a, b, y) ||
        !ninetoothed::all_aligned_16(a, b, y) || a.stride(1) != 1 ||
        y.stride(1) != 1) {
      return false;
    }

    const int64_t m = ninetoothed::dim(y, 0);
    const int64_t n = ninetoothed::dim(y, 1);
    const int64_t k = ninetoothed::dim(a, 1);
    if (ninetoothed::dim(a, 0) != m) {
      return false;
    }

    const int tb = trans_b.value_or(0);
    int64_t w_s0 = 0;
    if (!extract_weight_stride(b, n, k, tb, w_s0) || (w_s0 % 16) != 0) {
      return false;
    }

    const bool ok_m1 = (m == 1 && k >= 1792 && (k % 256) == 0 && n >= 256);
    const bool known_sme_k = (k == 1792 || k == 3584 || k == 9472);
    const int64_t min_skinny_n = (m == 32) ? 3584 : 2048;
    const bool ok_skinny =
        ((m == 16 || m == 32) && known_sme_k && n >= min_skinny_n &&
         (n % 64) == 0 && a.stride(0) == k && w_s0 == k && y.stride(0) >= n &&
         (y.stride(0) % 16) == 0);
    return ok_m1 || ok_skinny;
  }

  static bool supports(const Config& config, const Tensor a, const Tensor b,
                       Tensor y) {
    return supports(config, a, b, std::nullopt, std::nullopt, std::nullopt,
                    std::nullopt, std::nullopt, y);
  }

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor>,
                  std::optional<float> alpha, std::optional<float>,
                  std::optional<int>, std::optional<int> trans_b,
                  Tensor y) const override {
    using View = ::ninetoothed::iluvatar::View;
    using Arg = ninetoothed::TritonArg<View>;
    const int64_t m = ninetoothed::dim(y, 0);
    const int64_t n = ninetoothed::dim(y, 1);
    const int64_t k = ninetoothed::dim(a, 1);
    const int64_t w_s0 =
        (trans_b.value_or(trans_b_) != 0) ? b.stride(0) : b.stride(1);
    const float alpha_val = alpha.value_or(alpha_);
    if (m != 1 && !iluvatar::sme_aligned(a, b, y)) {
      return iluvatar::launch_native<Gemm>(
          stream_, a, b, std::optional<Tensor>{},
          std::optional<float>{alpha_val}, std::optional<float>{0.f},
          std::optional<int>{0}, std::optional<int>{trans_b.value_or(trans_b_)},
          y);
    }

    if (m == 1) {
      ninetoothed::launch_by_dtype<View>(
          ::ninetoothed::iluvatar::nt_iluvatar_gemv_1row_bf16,
          ::ninetoothed::iluvatar::nt_iluvatar_gemv_1row_fp16, a,
          static_cast<uint64_t>(n), stream_,
          {Arg{a.data(), {n, k}, {0, 1}}, Arg{b.data(), {n, k}, {w_s0, 1}},
           Arg{&alpha_val}, Arg{y.data(), {n, 1}, {1, 1}}});
      return;
    }

    const int64_t k_tiles = k / 128;
    const int64_t a_s0 = a.stride(0);
    const int64_t y_s0 = y.stride(0);
    ninetoothed::TritonKernelFn<View> bf16_fn = nullptr;
    ninetoothed::TritonKernelFn<View> fp16_fn = nullptr;
    if (m == 16) {
      if (k == 1792) {
        bf16_fn = ::ninetoothed::iluvatar::nt_iluvatar_gemm_m16_k1792_bf16;
        fp16_fn = ::ninetoothed::iluvatar::nt_iluvatar_gemm_m16_k1792_fp16;
      } else if (k == 3584) {
        bf16_fn = ::ninetoothed::iluvatar::nt_iluvatar_gemm_m16_k3584_bf16;
        fp16_fn = ::ninetoothed::iluvatar::nt_iluvatar_gemm_m16_k3584_fp16;
      } else {
        bf16_fn = ::ninetoothed::iluvatar::nt_iluvatar_gemm_m16_k9472_bf16;
        fp16_fn = ::ninetoothed::iluvatar::nt_iluvatar_gemm_m16_k9472_fp16;
      }
    } else {
      if (k == 1792) {
        bf16_fn = ::ninetoothed::iluvatar::nt_iluvatar_gemm_m32_k1792_bf16;
        fp16_fn = ::ninetoothed::iluvatar::nt_iluvatar_gemm_m32_k1792_fp16;
      } else if (k == 3584) {
        bf16_fn = ::ninetoothed::iluvatar::nt_iluvatar_gemm_m32_k3584_bf16;
        fp16_fn = ::ninetoothed::iluvatar::nt_iluvatar_gemm_m32_k3584_fp16;
      } else {
        bf16_fn = ::ninetoothed::iluvatar::nt_iluvatar_gemm_m32_k9472_bf16;
        fp16_fn = ::ninetoothed::iluvatar::nt_iluvatar_gemm_m32_k9472_fp16;
      }
    }

    ninetoothed::launch_by_dtype<View>(
        bf16_fn, fp16_fn, a, static_cast<uint64_t>(n / 64), stream_,
        {Arg{a.data(), {1, m, n}, {0, 0, 0}},
         Arg{b.data(), {1, m, n}, {0, 0, 0}}, Arg{&k_tiles}, Arg{&a_s0},
         Arg{&w_s0}, Arg{&alpha_val}, Arg{y.data(), {1, m, n}, {0, y_s0, 1}}});
  }

 private:
  static bool extract_weight_stride(const Tensor b, int64_t n, int64_t k,
                                    int trans_b, int64_t& w_s0) {
    if (trans_b != 0) {
      if (ninetoothed::dim(b, 0) != n || ninetoothed::dim(b, 1) != k ||
          b.stride(1) != 1 || b.stride(0) < k) {
        return false;
      }
      w_s0 = b.stride(0);
      return true;
    }
    if (ninetoothed::dim(b, 0) != k || ninetoothed::dim(b, 1) != n ||
        b.stride(0) != 1 || b.stride(1) < k) {
      return false;
    }
    w_s0 = b.stride(1);
    return true;
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_GEMM_GEMM_H_
