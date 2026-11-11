#!/usr/bin/env python3
"""Validate a single warmed production-GU counter dispatch; no GPU calls."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifact', type=Path)
    args = parser.parse_args()
    root = args.artifact
    assert json.loads((root/'execution.json').read_text())['exit'] == 0
    numerical = json.loads((root/'probe/result.json').read_text())
    assert numerical['production_sha256'] == 'c382e33160a13dc979dc1e1bb5a31c79bc9324f3f503fddfefff383c3ddf8420'
    assert numerical['guards_and_immutable_sources_pass'] and numerical['repeated_outputs_bitexact_pass']
    assert numerical['decoder_bitexact_words'] == 188743680
    counters_path = root/'capture/waits_counter_collection.csv'
    trace_path = root/'capture/waits_kernel_trace.csv'
    counters = list(csv.DictReader(counters_path.open()))
    rows = list(csv.DictReader(trace_path.open()))
    exact = 'mmb_iq2_selector_routed_glu_kernel<128, 128, 32, 64, 48, true>'
    matching = [row for row in rows if exact in row['Kernel_Name']]
    assert len(matching) == 672 and len(counters) == 4
    selected = matching[63]
    for row in counters:
        assert row['Dispatch_Id'] == selected['Dispatch_Id']
        assert row['Correlation_Id'] == selected['Correlation_Id']
        assert row['Start_Timestamp'] == selected['Start_Timestamp']
        assert row['End_Timestamp'] == selected['End_Timestamp']
        assert row['Kernel_Name'] == selected['Kernel_Name']
    assert [int(selected[k]) for k in ['Grid_Size_X','Grid_Size_Y','Grid_Size_Z']] == [4608,8,1]
    assert int(selected['LDS_Block_Size']) == 55296 and int(selected['Scratch_Size']) == 0
    values = {row['Counter_Name']:float(row['Counter_Value']) for row in counters}
    assert set(values) == {'SQ_WAVE_CYCLES','SQ_WAIT_IFETCH','SQ_WAIT_BARRIER','SQ_WAIT_CNT_ANY'}
    assert values['SQ_WAVE_CYCLES'] > 0 and all(value >= 0 for value in values.values())
    maps = root/'probe/loaded-maps.txt'
    paths = sorted({Path(line.split()[-1]) for line in maps.read_text().splitlines()})
    assert all(path.exists() for path in paths)
    result = {'scope':'one warmed whole-dispatch eight-expert synthetic GU; current code object, not whole-server matrix utilization. Ratios follow gfx115x rocprofiler-compute wave-lifetime formulas; overlapping categories are not summed or called device wall savings.',
              'matching_dispatches':len(matching), 'selected_matching_ordinal':64,
              'selected_trace_row':selected, 'counter_values':values,
              'wave_lifetime_ratio_percent':{key:100*value/values['SQ_WAVE_CYCLES'] for key,value in values.items() if key != 'SQ_WAVE_CYCLES'},
              'numerical_and_guards_pass':True, 'production_code_object_sha256':numerical['production_sha256'],
              'loaded_libraries_sha256':{str(path):sha(path) for path in paths},
              'input_sha256':{str(path.relative_to(root)):sha(path) for path in [root/'plan.json',root/'execution.json',root/'driver.log',root/'probe/result.json',maps,counters_path,trace_path]}}
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
