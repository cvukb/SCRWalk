#include <stdexcept>

#include "scrwalk/ensemble.hpp"

namespace scrwalk {
struct MetalBackend::Impl {};
std::string MetalBackend::device_name() { return {}; }
MetalBackend::MetalBackend(const Complex&, PageVector<i32>&, PageVector<ChainHead>&, PageVector<u32>&,
                           PageVector<u32>&) {
  throw std::runtime_error("built without Metal");
}
MetalBackend::~MetalBackend() = default;
void MetalBackend::rejection(WalkParams) {}
void MetalBackend::tau_leap(const WalkParams&, u64, u64) {}
}  // namespace scrwalk
