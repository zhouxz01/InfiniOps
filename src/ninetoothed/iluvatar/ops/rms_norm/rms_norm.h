#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_RMS_NORM_RMS_NORM_H_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_RMS_NORM_RMS_NORM_H_

#include <cstdint>

#include "iluvatar_kernels.hpp"
#include "ninetoothed/iluvatar/outputs.hpp"
#include "ninetoothed/ops/rms_norm/dispatch.h"

namespace infini::ops {

namespace detail {

struct IluvatarRmsNormBackend {
  static constexpr Device::Type kDevice = Device::Type::kIluvatar;
  using View = ::ninetoothed::iluvatar::View;
  static constexpr auto kKernel256Bf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_rms_norm_256_bf16;
  static constexpr auto kKernel256Fp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_rms_norm_256_fp16;
  static constexpr auto kKernel8192Bf16 =
      ::ninetoothed::iluvatar::nt_iluvatar_rms_norm_8192_bf16;
  static constexpr auto kKernel8192Fp16 =
      ::ninetoothed::iluvatar::nt_iluvatar_rms_norm_8192_fp16;
};

}  // namespace detail

template <>
class Operator<RmsNorm, Device::Type::kIluvatar, 9>
    : public triton_aot::RmsNormDispatch<detail::IluvatarRmsNormBackend> {
 public:
  using RmsNormDispatch::RmsNormDispatch;
  using RmsNormDispatch::operator();

  static bool supports(const Tensor input, const Tensor weight, float,
                       const Tensor out) {
    return supports(input, weight, out);
  }

  static bool supports(const Tensor input, const Tensor weight,
                       const Tensor out) {
    if (input.ndim() == 3 && out.ndim() == 3) {
      if (input.size(0) == 0 || input.size(1) == 0) return false;
      iluvatar::output_span(out);
    }
    if (RmsNormDispatch::supports(input, weight, out)) {
      return true;
    }
    if (!Valid(input, weight, out) ||
        !triton_aot::all_on_device(Device::Type::kIluvatar, input, weight,
                                   out) ||
        !triton_aot::all_same_dtype(input, weight, out) ||
        !weight.IsContiguous() ||
        !triton_aot::all_aligned_16(input, weight, out)) {
      return false;
    }
    if (input.ndim() != 3 || out.ndim() != 3) {
      return false;
    }
    const int64_t width = triton_aot::dim(input, 2);
    const int64_t d1 = triton_aot::dim(input, 1);
    if (width <= 0 || width > 256 || width % 16 != 0 || d1 <= 0) {
      return false;
    }
    return input.strides()[2] == 1 && out.strides()[2] == 1 &&
           input.strides()[0] % 16 == 0 && input.strides()[1] % 16 == 0 &&
           out.strides()[0] % 16 == 0 && out.strides()[1] % 16 == 0;
  }

  void operator()(const Tensor input, const Tensor weight, float eps,
                  Tensor out) const override {
    if (!input.data() || !weight.data() || !out.data() ||
        !supports(input, weight, out)) {
      throw std::invalid_argument("Invalid Iluvatar RMSNorm invocation");
    }
    if (input.ndim() == 3 && (!input.IsContiguous() || !out.IsContiguous())) {
      using View = ::ninetoothed::iluvatar::View;
      using Arg = triton_aot::TritonArg<View>;

      const int64_t d0 = triton_aot::dim(input, 0);
      const int64_t d1 = triton_aot::dim(input, 1);
      const int64_t width = triton_aot::dim(input, 2);
      const int64_t rows = d0 * d1;
      const int64_t in_s0 = input.strides()[0];
      const int64_t in_s1 = input.strides()[1];
      const int64_t out_s0 = out.strides()[0];
      const int64_t out_s1 = out.strides()[1];

      triton_aot::launch_by_dtype<View>(
          ::ninetoothed::iluvatar::nt_iluvatar_rms_norm_256_3d_bf16,
          ::ninetoothed::iluvatar::nt_iluvatar_rms_norm_256_3d_fp16, input,
          static_cast<uint64_t>(rows), stream_,
          {triton_aot::ptr_arg<View>(input.data()),
           triton_aot::ptr_arg<View>(weight.data()),
           triton_aot::ptr_arg<View>(out.data()), Arg{&rows}, Arg{&width},
           Arg{&d1}, Arg{&in_s0}, Arg{&in_s1}, Arg{&out_s0}, Arg{&out_s1},
           Arg{&eps}});
      return;
    }

    RmsNormDispatch::operator()(input, weight, eps, out);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OPS_RMS_NORM_RMS_NORM_H_
