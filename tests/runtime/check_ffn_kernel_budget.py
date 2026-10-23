"""Host-only classification/arithmetic test; no trace or model input."""
import importlib.util
from pathlib import Path

path = Path(__file__).resolve().parents[2] / "tools/diagnostics/analyze_ffn_kernel_budget.py"
spec = importlib.util.spec_from_file_location("ffn_budget", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
names = [
    "ds41_mixed::compact_gate_up(unsigned long const*)",
    "ds41_iq1::route_q2_k_four_rows<16>(void*)",
    "ds41_iq1::route_gemv<10, 16>(void*)",
    "(anonymous namespace)::routed<4, true>(void*)",
    "(anonymous namespace)::routed<4, false>(void*)",
    "ds41_mixed::prepare_native(void*)",
    "ds41_fp4::prepare(void*)",
    "ds41_fp4::quantize_hidden(void*)",
    "ds41_fp4::copy_outputs(void*)",
    "ds41_iq1::quantize_rows(void*)",
    "ds41_sum_batched_routes(void*)",
]
rows = [{"name": name, "count": 2, "summed_ns": 4000000} for name in names]
rows += [{"name": "unrelated_kernel", "count": 1, "summed_ns": 12000000}]
summary = {"steps": 2}
report = {"clock": "monotonic_ns", "clock_status": "explicit_unverified", "limitations": [],
          "cases": [{"name": "cold", "spec_summary": summary,
                     "round_count_status": "exact_native_terminal",
                     "native_session": {"top_kernels": rows, "kernel_summed_ns": 56000000,
                                        "kernel_union_ns": 50000000, "wall_ns": 60000000}},
                    {"name": "missing", "spec_summary": None,
                     "round_count_status": "unknown_missing_or_ambiguous_summary"}]}
result = module.supplement(report)
a, b = result["cases"]
assert a["named_ffn_ms_per_round"] == 22
assert a["all_kernel_sum_ms_per_round"] == 28
assert a["kernel_union_ms_per_round"] == 25
assert a["native_wall_ms_per_round"] == 30
assert a["groups"]["native_gate_up"]["ms_per_round"] == 2
assert a["groups"]["compact_q2_down"]["count"] == 4
assert a["groups"]["native_input_prepare"]["count"] == 4
assert a["groups"]["native_down"]["share_of_named_ffn_summed_time"] == 1/11
assert "groups" not in b
# Zero terminal steps must not invent per-round measurements.
summary["steps"] = 0
assert module.supplement(report)["cases"][0]["named_ffn_ms_per_round"] is None
print("PASS FFN kernel-name classification, summed-time denominators, missing/zero steps")
