#pragma once
#include "expert_maintenance.h"
namespace luce::deepseek4::maintenance {
// Explicit offline diagnostic, executed only by the idle CPU maintenance worker.
void export_calibration_samples(const SampleBatch &, const IdleLease &);
} // namespace luce::deepseek4::maintenance
