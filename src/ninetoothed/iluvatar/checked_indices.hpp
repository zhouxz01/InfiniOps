#ifndef INFINI_OPS_NINETOOTHED_ILUVATAR_CHECKED_INDICES_HPP_
#define INFINI_OPS_NINETOOTHED_ILUVATAR_CHECKED_INDICES_HPP_

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "tensor.h"

namespace infini::ops::iluvatar {

// Values can change on every cache hit. Read them on the producer stream
// before any indirect access. These providers must opt out of graph capture.
template <typename... Ts>
auto read_indices(void* stream, const Ts&... tensors) {
  const std::array<const Tensor*, sizeof...(Ts)> inputs{&tensors...};
  std::array<std::vector<int32_t>, sizeof...(Ts)> result;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const auto& t = *inputs[i];
    if (!t.data() || t.dtype() != DataType::kInt32 || !t.IsContiguous()) {
      throw std::invalid_argument("Expected contiguous int32 device indices");
    }
    result[i].resize(t.numel());
  }
  auto queue = static_cast<cudaStream_t>(stream);
  cudaError_t status = cudaSuccess;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    status = cudaMemcpyAsync(result[i].data(), inputs[i]->data(),
                             result[i].size() * sizeof(int32_t),
                             cudaMemcpyDeviceToHost, queue);
    if (status != cudaSuccess) break;
  }
  // Drain previously submitted copies even if a later submission failed.
  if (cudaStreamSynchronize(queue) != cudaSuccess || status != cudaSuccess) {
    throw std::runtime_error("Failed to read Iluvatar device indices");
  }
  return result;
}

inline void check_pages(const int32_t* row, std::size_t pitch, std::size_t pool,
                        int64_t length, int64_t bound) {
  if (length < 0 || (bound > 0 && length > bound) ||
      static_cast<std::size_t>((length + 255) / 256) > pitch) {
    throw std::out_of_range("KV length exceeds page table or declared bound");
  }
  for (int64_t j = 0; j < (length + 255) / 256; ++j) {
    if (row[j] < 0 || static_cast<std::size_t>(row[j]) >= pool) {
      throw std::out_of_range("Invalid KV page");
    }
  }
}

inline void check_prefill(void* stream, const Tensor& q, const Tensor& k,
                          const Tensor& cu_q, const Tensor& cu_k,
                          const Tensor& table, int64_t max_q, int64_t max_k) {
  const auto batch = table.size(0);
  const auto pitch = table.size(1);
  const auto [qs, ks, pages] = read_indices(stream, cu_q, cu_k, table);
  if (qs.size() != batch + 1 || ks.size() != qs.size() || qs.front() != 0 ||
      ks.front() != 0 || qs.back() < 0 ||
      static_cast<std::size_t>(qs.back()) != q.size(0)) {
    throw std::invalid_argument("Invalid cumulative sequence boundaries");
  }
  for (std::size_t i = 0; i < batch; ++i) {
    const int64_t queries = static_cast<int64_t>(qs[i + 1]) - qs[i];
    const int64_t length = static_cast<int64_t>(ks[i + 1]) - ks[i];
    if (queries < 0 || queries > max_q || length < 0 || length > max_k) {
      throw std::invalid_argument("Invalid cumulative sequence length");
    }
    if (queries)
      check_pages(pages.data() + i * pitch, pitch, k.size(0), length, max_k);
  }
}

}  // namespace infini::ops::iluvatar

#endif  // INFINI_OPS_NINETOOTHED_ILUVATAR_CHECKED_INDICES_HPP_
