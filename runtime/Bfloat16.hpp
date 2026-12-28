#pragma once

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

namespace splash {

// The bits of value where it is exactly a bf16.
[[nodiscard]] inline std::optional<uint16_t> exactBfloat16(float value) {
  const auto bits = std::bit_cast<uint32_t>(value);
  if (bits & 0xFFFFu) return std::nullopt;
  return static_cast<uint16_t>(bits >> 16);
}

// The bf16 nearest a finite value, ties to even.
[[nodiscard]] inline uint16_t roundBfloat16(float value) {
  const auto bits = std::bit_cast<uint32_t>(value);
  return static_cast<uint16_t>((bits + 0x7FFFu + (bits >> 16 & 1u)) >> 16);
}

[[nodiscard]] inline float widenBfloat16(uint16_t bits) { return std::bit_cast<float>(uint32_t{bits} << 16); }

// `bits` are an F16 value's with float16, else a bf16's.
[[nodiscard]] inline float widenFloat16(uint16_t bits, bool float16) {
  return float16 ? static_cast<float>(std::bit_cast<__fp16>(bits)) : widenBfloat16(bits);
}

// E4M3: 1.mmm * 2^(e - 7), or m * 2^-9 for e 0; no infinities, NaN only at S.1111.111.
[[nodiscard]] inline float widenFloat8(uint8_t bits) {
  const int exponent = bits >> 3 & 15, mantissa = bits & 7;
  const float magnitude = exponent == 15 && mantissa == 7 ? std::numeric_limits<float>::quiet_NaN()
                          : exponent                      ? std::ldexp(float(8 + mantissa), exponent - 10)
                                                          : std::ldexp(float(mantissa), -9);
  return bits & 0x80 ? -magnitude : magnitude;
}

} // namespace splash
