"""Bounded official-encoding teacher exports and full-vocabulary comparisons.

The teacher preserves released FP4/FP8/BF16 weights; it is not an unavailable
pre-quantization BF16 checkpoint. Candidate files must come from exactly the
recorded token prefixes, without a chat-template/tokenizer round trip.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
import signal
import subprocess
import time
import numpy as np
import torch
from ds41_quality import distribution_metrics


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def export_teacher(args):
    from ds41_model import TargetRuntime
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    cases = json.loads(args.cases.read_text())
    if not isinstance(cases, list) or not 1 <= len(cases) <= 16:
        raise ValueError('one to sixteen explicit text cases required')
    runtime = TargetRuntime(str(args.catalog), max_context=256,
                            expert_budget=args.expert_gib << 30,
                            progress=lambda text: print(text, flush=True))
    record = dict(status='RUNNING', source_identity=runtime.checkpoint.metadata['source_identity'],
                  teacher='TargetRuntime released-encoding reference',
                  source_precision='Official mixed FP4/FP8/BF16; no added expert quantization',
                  catalog_sha256=digest(args.catalog), cases_sha256=digest(args.cases),
                  runtime_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  scope='Short sequence fidelity screen; not long-context or broad task acceptance', positions=[])
    prefixes = []
    write_json(root / 'manifest.json', record)
    def timeout(signum, frame):
        raise TimeoutError('reference case exceeds 600 seconds')
    old_handler = signal.signal(signal.SIGALRM, timeout)
    try:
        for case in cases:
            if set(case) != {'id', 'prompt'} or not isinstance(case['prompt'], str):
                raise ValueError('cases require id and prompt only')
            runtime.reset()
            ids = runtime.tokenizer.encode(case['prompt'], add_special_tokens=True)
            if not 1 <= len(ids) < 200:
                raise ValueError('reference screen prompts must contain 1..199 tokens')
            prefix = list(ids)
            signal.alarm(600)
            try:
                for step in range(args.tokens):
                    before = time.monotonic()
                    tokens = prefix if step == 0 else [prefix[-1]]
                    position = 0 if step == 0 else len(prefix)-1
                    _, logits, _ = runtime.forward(torch.tensor([tokens], device='cuda', dtype=torch.long), position)
                    row = logits.detach().float().cpu().reshape(-1).numpy()
                    if not np.isfinite(row).all():
                        raise ValueError('nonfinite teacher logits')
                    winner = int(row.argmax())
                    index = len(record['positions'])
                    path = root / f'teacher-{index}.bin'
                    row.astype('<f4').tofile(path)
                    prefixes.append(' '.join(map(str, prefix)))
                    record['positions'].append(dict(index=index, case=case['id'], step=step,
                        prefix_token_ids=prefix.copy(), reference_token=winner,
                        reference_token_text=runtime.tokenizer.decode([winner]),
                        vocab_size=len(row), logits_file=path.name, logits_sha256=digest(path),
                        wall_s=time.monotonic()-before))
                    (root / 'token-prefixes.txt').write_text('\n'.join(prefixes)+'\n')
                    write_json(root / 'manifest.json', record)
                    print(json.dumps(record['positions'][-1]), flush=True)
                    prefix.append(winner)
                    # Retain the EOS decision, but never evaluate a synthetic
                    # continuation after the reference has ended the sequence.
                    if winner == runtime.tokenizer.eos_token_id:
                        break
            finally:
                signal.alarm(0)
        record['status'] = 'COMPLETE'
        record['token_prefixes_sha256'] = digest(root / 'token-prefixes.txt')
        write_json(root / 'manifest.json', record)
    finally:
        signal.signal(signal.SIGALRM, old_handler)
        runtime.close()


def compare(args):
    manifest = json.loads((args.teacher / 'manifest.json').read_text())
    if manifest['status'] != 'COMPLETE':
        raise ValueError('incomplete teacher')
    if digest(args.teacher / 'token-prefixes.txt') != manifest['token_prefixes_sha256']:
        raise ValueError('teacher token prefixes changed')
    expected = [p['prefix_token_ids'] for p in manifest['positions']]
    actual = [[int(x) for x in line.split()] for line in args.candidate_tokens.read_text().splitlines()]
    if actual != expected:
        raise ValueError('candidate was not evaluated on exact teacher prefixes')
    refs, candidates, rows = [], [], []
    for p in manifest['positions']:
        refpath = args.teacher / p['logits_file']
        if digest(refpath) != p['logits_sha256']:
            raise ValueError('teacher logits checksum mismatch')
        gotpath = Path(f'{args.candidate_prefix}-{p["index"]}.bin')
        ref = torch.from_numpy(np.fromfile(refpath, dtype='<f4').copy())
        got = torch.from_numpy(np.fromfile(gotpath, dtype='<f4').copy())
        if ref.numel() != p['vocab_size'] or got.shape != ref.shape:
            raise ValueError('logits size mismatch')
        metrics = distribution_metrics(ref, got)
        rows.append(dict(case=p['case'], step=p['step'], candidate_sha256=digest(gotpath), **metrics))
        refs.append(ref); candidates.append(got)
    ref_tensor = torch.stack(refs).double()
    got_tensor = torch.stack(candidates).double()
    labels = ref_tensor.argmax(-1, keepdim=True)
    reference_nll = -ref_tensor.log_softmax(-1).gather(-1, labels).mean()
    candidate_nll = -got_tensor.log_softmax(-1).gather(-1, labels).mean()
    continuation_score = dict(
        reference_greedy_continuation_nll=float(reference_nll),
        candidate_greedy_continuation_nll=float(candidate_nll),
        reference_greedy_continuation_ppl=float(reference_nll.exp()),
        candidate_greedy_continuation_ppl=float(candidate_nll.exp()),
        scope='Teacher-chosen tokens on listed short continuations, not held-out corpus perplexity')
    result = dict(status='COMPLETE', teacher_manifest_sha256=digest(args.teacher/'manifest.json'),
                  candidate_revision=args.candidate_revision, positions=rows,
                  aggregate=distribution_metrics(torch.stack(refs), torch.stack(candidates)),
                  continuation_score=continuation_score,
                  scope='Full-vocabulary teacher-forced distribution fidelity on explicitly listed short prefixes; no automatic quality acceptance threshold')
    if getattr(args, 'candidate_execution_log', None):
        execution = re.findall(r'^QUALITY_POSITION (\d+) tokens=(\d+) path=(prefill_seed|q1_decode) cached_prefix_tokens=(\d+)$',
                               args.candidate_execution_log.read_text(), re.MULTILINE)
        if len(execution) != len(expected):
            raise ValueError('incomplete incremental execution evidence')
        groups = {'prefill_seed': [], 'q1_decode': []}
        for index, (row_id, tokens, path, cached) in enumerate(execution):
            position = manifest['positions'][index]
            required_path = 'prefill_seed' if position['step'] == 0 else 'q1_decode'
            if (int(row_id) != index or int(tokens) != len(expected[index]) or
                    path != required_path or int(cached) != (0 if path == 'prefill_seed' else len(expected[index])-1)):
                raise ValueError('incremental execution does not match teacher prefixes')
            rows[index]['execution_path'] = path
            groups[path].append(index)
        result['execution_log_sha256'] = digest(args.candidate_execution_log)
        result['by_execution_path'] = {
            path: dict(positions=len(indices), **distribution_metrics(
                torch.stack([refs[i] for i in indices]),
                torch.stack([candidates[i] for i in indices])))
            for path, indices in groups.items() if indices}
    write_json(args.output, result)
    print(json.dumps(result['aggregate'], indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    teacher = sub.add_parser('teacher')
    teacher.add_argument('--catalog', type=Path, required=True)
    teacher.add_argument('--cases', type=Path, required=True)
    teacher.add_argument('--output', type=Path, required=True)
    teacher.add_argument('--tokens', type=int, default=4)
    teacher.add_argument('--expert-gib', type=int, default=8)
    candidate = sub.add_parser('compare')
    candidate.add_argument('--teacher', type=Path, required=True)
    candidate.add_argument('--candidate-prefix', required=True)
    candidate.add_argument('--candidate-tokens', type=Path, required=True)
    candidate.add_argument('--candidate-revision', required=True)
    candidate.add_argument('--candidate-execution-log', type=Path,
                           help='Require incremental probe row evidence and report seed/q1 metrics separately')
    candidate.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.command == 'teacher':
        if not 1 <= args.tokens <= 32 or not 1 <= args.expert_gib <= 32:
            p.error('tokens 1..32 and expert-gib 1..32 required')
        export_teacher(args)
    else:
        compare(args)

if __name__ == '__main__':
    main()
