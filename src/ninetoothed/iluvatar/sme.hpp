#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_SME_HPP_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_SME_HPP_

#include <cstdint>
#include <stdexcept>

#include "operator.h"

namespace infini::ops::iluvatar {

// The operator cache distinguishes 16-byte alignment only. Decide on every
// invocation, including the first, so either address order is safe.
template <typename... Ts>
bool sme_aligned(const Ts&... tensors) {
  if ((... || (tensors.data() == nullptr))) {
    throw std::invalid_argument("Null SME operand");
  }
  return (... && (reinterpret_cast<std::uintptr_t>(tensors.data()) % 64 == 0));
}

// Bypass automatic dispatch. BLAS and the native HD256 paths need no workspace.
template <typename Key, typename... Args>
void launch_native(void* stream, const Args&... args) {
  Operator<Key, Device::Type::kIluvatar, 0> native(args...);
  native.set_stream(stream);
  native(args...);
}

}  // namespace infini::ops::iluvatar

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_SME_HPP_
