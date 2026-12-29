#pragma once

#include "metal/MetalBackend.hpp"

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <string_view>

namespace splash::ops {

// A BF16 tensor by name and shape in the loaded image, including a projection's padding.
using PaddleTensor = std::function<metal::MetalBuffer(std::string_view, std::initializer_list<uint32_t>)>;

} // namespace splash::ops
