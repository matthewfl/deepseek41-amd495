#pragma once
#include "paged_verifier_working_set.h"
#include <cstdint>
namespace luce::common {
// All slot counts, widths and independent compressor phases in the steady
// history band. The lower bound is part of admission, not a sizing shortcut
// that permits execution on an unmeasured early-history topology.
struct PagedMtpCohortWorkingSet : PagedVerifierWorkingSet {
    uint32_t minimum_context = 0, maximum_context = 0, maximum_rows = 0;
};
PagedMtpCohortWorkingSet size_paged_mtp_cohort_working_set(
    PreparedModelDescriptors &, ggml_backend_buffer_type_t,
    uint32_t minimum_context, uint32_t maximum_context);
}
