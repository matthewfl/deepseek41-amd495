#!/usr/bin/env python3
"""CPU-only tests, mocked HTTP; never launches a model/server."""
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import screen

cases, sha = screen.load_cases(Path(__file__).with_name('cases.json'))
for case in cases['cases']:
    answer = json.dumps(case['expected'], indent=2, sort_keys=True)
    assert screen.score(answer, case['expected'])['status'] == 'passed'
assert screen.score(' { "total": 46.000 } ', {'total': 46})['status'] == 'passed'
assert screen.score('{"total":true}', {'total': 1})['status'] == 'failed'
assert screen.score('{"total":1,"total":46}', {'total': 46})['status'] == 'failed'
assert screen.score('{"total":NaN}', {'total': 46})['status'] == 'failed'
assert screen.score('```json\n{}\n```', {})['status'] == 'failed'
assert screen.score(None, {})['status'] == 'unscored'
# Independent finite-domain check of the deliberately inconsistent puzzle.
assert not any(sum([color == 'red', color == 'blue', color != 'green']) == 1
               for color in ('red', 'blue', 'green'))

class Response(io.BytesIO):
    status = 200

captured = []
def request(req, timeout):
    value = json.loads(req.data); captured.append(value)
    assert value['max_tokens'] <= 96 and not value['stream']
    assert 'expected' not in req.data.decode()
    return Response(json.dumps({'model':'response-model', 'choices':[{'message':{'content':'{"boxes":160}'}, 'finish_reason':'stop'}], 'usage':{'completion_tokens':7}}).encode())
with patch('urllib.request.urlopen', request):
    row = screen.run_one('http://unused', 'requested-model', cases['system'], cases['cases'][0], 96, 1)
assert row['evaluation']['status'] == 'passed' and row['response_model'] == 'response-model'
assert row['raw_response'] and row['request_sha256'] and row['wall_seconds'] >= 0
with tempfile.TemporaryDirectory() as tmp:
    ref = Path(tmp)/'ref.json'
    # A saved official answer may itself be wrong. It is NOT the answer key.
    ref.write_text(json.dumps({'dataset_sha256':sha, 'identity':{'label':'official saved'}, 'cases':[{'id':'integer_arithmetic','answer':'{"boxes":1}'}]}))
    compared = screen.compare_reference(ref, sha, cases['cases'])
    assert compared['totals'] == {'passed':0,'failed':1,'unscored':11}
    try:
        screen.compare_reference(ref, 'other-dataset', cases['cases'])
        raise AssertionError('mismatch accepted')
    except ValueError:
        pass
print('PASS 12 semantic task checkers, independent truth-table validation, numeric/type/JSON ambiguity rejects, mocked HTTP raw/provenance capture, official-answer independent scoring, missing/mismatched reference failclosed; CPU only')
