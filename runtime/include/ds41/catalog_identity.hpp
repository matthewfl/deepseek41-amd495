#pragma once
#include <filesystem>
#include <string>
namespace ds41 {
// Validates the existing catalog schema/source identity without reading any
// checkpoint tensor payload. C++17 facade for native descriptor construction.
std::string catalog_source_identity(const std::filesystem::path &catalog);
} // namespace ds41
