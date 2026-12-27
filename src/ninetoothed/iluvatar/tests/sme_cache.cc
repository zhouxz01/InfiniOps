// CPU-only regression. No allocation on the device named by the metadata.
#include <cstddef>
#include <unordered_map>

#include "ninetoothed/iluvatar/sme.hpp"

int main() {
  using namespace infini::ops;
  alignas(64) unsigned char storage[256]{};
  const Device device{Device::Type::kIluvatar};
  auto view = [&](int offset) {
    return Tensor(storage + offset, Tensor::Shape{1, 8}, DataType::kBFloat16,
                  device);
  };
  const auto aligned = view(0);
  for (int first : {0, 16}) {
    std::unordered_map<detail::CacheKey, int> hits;
    for (int offset : {first, 16 - first, first}) {
      auto current = view(offset);
      ++hits[detail::CacheKey::Build(current, aligned, aligned)];
      const bool expected = offset == 0;
      if (iluvatar::sme_aligned(current, aligned, aligned) != expected ||
          iluvatar::sme_aligned(aligned, current, aligned) != expected ||
          iluvatar::sme_aligned(aligned, aligned, current) != expected ||
          iluvatar::sme_aligned(current, aligned) != expected ||
          iluvatar::sme_aligned(aligned, current) != expected)
        return 1;
    }
    if (hits.size() != 1 || hits.begin()->second != 3) return 2;
  }
}
