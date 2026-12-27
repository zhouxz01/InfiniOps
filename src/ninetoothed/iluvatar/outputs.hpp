#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_OUTPUTS_HPP_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_OUTPUTS_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "tensor.h"

namespace infini::ops::iluvatar {

// Visit axes from inner to outer, ignoring singleton strides. Each new
// slice must start beyond the span of all faster-varying axes.
inline std::size_t output_span(const Tensor& t) {
  std::array<int, 4> axes{0, 1, 2, 3};
  if (t.ndim() > axes.size() || t.strides().size() != t.ndim()) {
    throw std::invalid_argument("Invalid output rank or strides");
  }
  auto end = axes.begin() + t.ndim();
  std::sort(axes.begin(), end,
            [&](int a, int b) { return t.stride(a) < t.stride(b); });
  std::size_t span = 1;
  for (auto it = axes.begin(); it != end; ++it) {
    const auto extent = t.size(*it);
    if (extent == 0) return 0;
    if (extent == 1) continue;
    const auto stride = t.stride(*it);
    if (stride <= 0 || static_cast<std::size_t>(stride) < span ||
        extent - 1 > (std::numeric_limits<int64_t>::max() - span) / stride) {
      throw std::invalid_argument("Overlapping or oversized output");
    }
    span += (extent - 1) * stride;
  }
  return span;
}

inline void require_disjoint(const Tensor& a, const Tensor& b,
                             std::size_t item_bytes) {
  auto x = reinterpret_cast<std::uintptr_t>(a.data());
  auto y = reinterpret_cast<std::uintptr_t>(b.data());
  const auto nx = output_span(a);
  const auto ny = output_span(b);
  if (x && y && nx && ny &&
      (x <= y ? (y - x) / item_bytes < nx : (x - y) / item_bytes < ny)) {
    throw std::invalid_argument("Aliased output tensors");
  }
}

}  // namespace infini::ops::iluvatar

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_OUTPUTS_HPP_
