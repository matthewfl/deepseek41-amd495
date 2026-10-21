// Native VMM owner adapter for the backend-independent catalog lifecycle.
#pragma once
#include "vmm_expert_arena.h"
#include "baseline_catalog.h"
namespace luce::common {
using VmmBaselineCatalog=BaselineCatalog<VmmExpertArena::Group>;
}
