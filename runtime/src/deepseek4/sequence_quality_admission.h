#pragma once
#include <cerrno>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>
#include <string>
namespace luce::deepseek4 {
struct SequenceQualityAdmission {
    uint64_t teacher_bytes = 0, workspace_bytes = 0;
    bool inside_mandatory_bank = false;
    uint64_t additional_workspace_bytes()const noexcept{return inside_mandatory_bank?0:workspace_bytes;}
};
inline SequenceQualityAdmission sequence_quality_admission() {
    const char *dir = std::getenv("LUCE_DS41_SEQUENCE_QUALITY_TEACHER_DIR");
    if (!dir || !*dir) return {};
    uint64_t mib = 64;
    if (const char *value = std::getenv("LUCE_DS41_SEQUENCE_QUALITY_WORKSPACE_MIB")) {
        char *end = nullptr;errno = 0;
        const auto parsed = std::strtoull(value, &end, 10);
        if (errno || end == value || *end || parsed < 16 || parsed > 512)
            throw std::invalid_argument("sequence quality workspace must be16..512MiB");
        mib = parsed;
    }
    const char *parent=std::getenv("LUCE_DS41_SEQUENCE_QUALITY_IN_MANDATORY_BANK");
    if(parent&&std::string(parent)!="0"&&std::string(parent)!="1")
        throw std::invalid_argument("LUCE_DS41_SEQUENCE_QUALITY_IN_MANDATORY_BANK must be0or1");
    return {16ull << 20, mib << 20, parent&&std::string(parent)=="1"};
}
}
