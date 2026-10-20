#!/usr/bin/env python3
"""Explicit manual HTTP screen. Stdlib only; no server launch or GPU management."""
import argparse
import datetime as dt
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_cases(path):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    assert data['schema'] == 1 and 1 <= data['max_output_tokens'] <= 96
    cases = data['cases']
    assert 1 <= len(cases) <= 32 and len({x['id'] for x in cases}) == len(cases)
    for case in cases:
        assert isinstance(case['expected'], dict) and isinstance(case['prompt'], str)
    return data, digest(raw)


def same(actual, expected):
    # Structural/semantic equality, never token/string matching of generated text.
    if isinstance(expected, bool):
        return type(actual) is bool and actual == expected
    if expected is None:
        return actual is None
    if isinstance(expected, (int, float, Decimal)):
        return (type(actual) in (int, float, Decimal)
                and Decimal(str(actual)).is_finite()
                and Decimal(str(actual)) == Decimal(str(expected)))
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and actual.keys() == expected.keys()
                and all(same(actual[k], v) for k, v in expected.items()))
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(same(a, b) for a, b in zip(actual, expected)))
    return type(actual) is type(expected) and actual == expected


def score(answer, expected):
    if not isinstance(answer, str):
        return {'status': 'unscored', 'reason': 'missing_text_answer'}
    try:
        def no_constant(value):
            raise ValueError('nonfinite JSON constant: ' + value)
        def unique(pairs):
            out = {}
            for key, value in pairs:
                if key in out:
                    raise ValueError('duplicate JSON key')
                out[key] = value
            return out
        actual = json.loads(answer.strip(), parse_float=Decimal,
                            parse_constant=no_constant, object_pairs_hook=unique)
    except (ValueError, TypeError):
        return {'status': 'failed', 'reason': 'answer_is_not_unambiguous_json'}
    ok = same(actual, expected)
    return {'status': 'passed' if ok else 'failed',
            'reason': 'task_constraints_satisfied' if ok else 'task_constraints_not_satisfied'}


def totals(rows):
    return {s: sum(x['evaluation']['status'] == s for x in rows)
            for s in ('passed', 'failed', 'unscored')}


def compare_reference(path, dataset_hash, cases):
    raw = Path(path).read_bytes()
    ref = json.loads(raw)
    if ref.get('dataset_sha256') != dataset_hash:
        raise ValueError('reference dataset hash mismatch; never align by index or prompt guess')
    answers = ref.get('cases', [])
    if len({x['id'] for x in answers}) != len(answers):
        raise ValueError('duplicate reference case id')
    by_id = {x['id']: x for x in answers}
    unknown = set(by_id) - {x['id'] for x in cases}
    if unknown:
        raise ValueError('unknown reference cases: ' + ','.join(sorted(unknown)))
    rows = []
    for case in cases:
        saved = by_id.get(case['id'], {})
        answer = saved.get('answer')
        evaluation = ({'status': 'unscored', 'reason': 'incomplete_reference_answer'}
                      if saved.get('finish_reason') in ('length', 'deadline', 'runtime_error', 'in_progress')
                      else score(answer, case['expected']))
        rows.append({'id': case['id'], 'answer': answer, 'evaluation': evaluation})
    return {'artifact_sha256': digest(raw), 'identity': ref.get('identity', {}),
            'scope': 'Saved reference answers are independently checked against task constraints; not ground truth or token agreement.',
            'cases': rows, 'totals': totals(rows)}


def run_one(endpoint, model, system, case, max_tokens, timeout):
    request = {'model': model, 'messages': [{'role': 'system', 'content': system},
               {'role': 'user', 'content': case['prompt']}], 'temperature': 0,
               'max_tokens': max_tokens, 'stream': False}
    wire = json.dumps(request, ensure_ascii=False).encode()
    result = {'id': case['id'], 'category': case['category'], 'request': request,
              'request_sha256': digest(wire), 'answer': None}
    start = time.monotonic()
    try:
        req = urllib.request.Request(endpoint, wire, {'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            body = response.read((1 << 20) + 1)
            result['http_status'] = response.status
        result['wall_seconds'] = time.monotonic() - start
        result['raw_response'] = body[:1 << 20].decode('utf-8', errors='replace')
        if len(body) > 1 << 20:
            raise ValueError('response exceeds 1MiB bound')
        value = json.loads(body)
        choice = value['choices'][0]
        result.update(response_model=value.get('model'), usage=value.get('usage'),
                      finish_reason=choice.get('finish_reason'),
                      answer=choice['message'].get('content'))
        if result['finish_reason'] == 'length':
            result['evaluation'] = {'status': 'unscored', 'reason': 'output_token_limit_reached'}
        else:
            result['evaluation'] = score(result['answer'], case['expected'])
    except urllib.error.HTTPError as error:
        result.update(http_status=error.code, raw_response=error.read(1 << 20).decode('utf-8', errors='replace'),
                      evaluation={'status': 'unscored', 'reason': 'http_error', 'error': str(error)})
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        result['evaluation'] = {'status': 'unscored', 'reason': 'transport_or_protocol_error', 'error': str(error)}
    result.setdefault('wall_seconds', time.monotonic() - start)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, default=Path(__file__).with_name('cases.json'))
    parser.add_argument('--endpoint', default='http://127.0.0.1:8080/v1/chat/completions')
    parser.add_argument('--model', required=True)
    parser.add_argument('--identity', type=Path, required=True, help='Caller-declared checkpoint/runtime/precision provenance JSON')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--timeout', type=float, default=120)
    args = parser.parse_args()
    dataset, data_hash = load_cases(args.cases)
    identity_bytes = args.identity.read_bytes()
    identity = json.loads(identity_bytes)
    report = {'schema': 1, 'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
              'dataset_sha256': data_hash, 'evaluator_sha256': digest(Path(__file__).read_bytes()),
              'identity': identity, 'identity_sha256': digest(identity_bytes),
              'identity_scope': 'Caller declared; not independently verified by HTTP',
              'endpoint': args.endpoint, 'cases': [],
              'scope': 'Task-specific deterministic checks; no aggregate acceptance threshold or general model-quality claim.'}
    # Validate reference before making any requests.
    if args.reference:
        report['reference'] = compare_reference(args.reference, data_hash, dataset['cases'])
    if args.output.exists():
        parser.error('output already exists; retain prior raw evidence')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    journal = args.output.with_name(args.output.name + '.partial.jsonl')
    with journal.open('x') as progress:
        progress.write(json.dumps({'header': report}, ensure_ascii=False) + '\n')
        progress.flush(); os.fsync(progress.fileno())
        for case in dataset['cases']:
            row = run_one(args.endpoint, args.model, dataset['system'], case,
                          dataset['max_output_tokens'], args.timeout)
            report['cases'].append(row)
            progress.write(json.dumps(row, ensure_ascii=False) + '\n')
            progress.flush(); os.fsync(progress.fileno())
            print(case['id'], row['evaluation']['status'], row['evaluation']['reason'], flush=True)
    report['totals'] = totals(report['cases'])
    # No overwrite, including races; interrupted runs cannot replace prior evidence.
    with args.output.open('x') as out:
        json.dump(report, out, indent=2, ensure_ascii=False)
        out.write('\n'); out.flush(); os.fsync(out.fileno())
    print(json.dumps(report['totals']))


if __name__ == '__main__':
    main()
