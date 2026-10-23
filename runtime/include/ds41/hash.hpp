#pragma once
#include <cstddef>
#include <string>

namespace ds41 {
// Shared checkpoint digest implementation; available to C++17 runtime callers.
// Throws on hashing failure and returns the lowercase hexadecimal SHA256.
std::string sha256(const void *data, std::size_t bytes);
} // namespace ds41
