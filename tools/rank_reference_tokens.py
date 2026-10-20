"""CPU analysis of saved, checksum-bound reference/candidate logits."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(teacher, candidate_prefix, quality_path, tokenizer_path, eos):
    manifest_path = teacher / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    quality = json.loads(quality_path.read_text())
    if (manifest['status'] != 'COMPLETE' or quality['status'] != 'COMPLETE'
            or quality['teacher_manifest_sha256'] != sha(manifest_path)
            or len(manifest['positions']) != len(quality['positions'])):
        raise ValueError('reference/candidate provenance mismatch')
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    rows, ended = [], set()
    for position, saved in zip(manifest['positions'], quality['positions']):
        ref_path = teacher / position['logits_file']
        got_path = Path(f'{candidate_prefix}-{position["index"]}.bin')
        if (sha(ref_path) != position['logits_sha256']
                or sha(got_path) != saved['candidate_sha256']
                or (saved['case'], saved['step']) != (position['case'], position['step'])):
            raise ValueError('saved logit checksum/row mismatch')
        ref = np.fromfile(ref_path, dtype='<f4').astype(np.float64)
        got = np.fromfile(got_path, dtype='<f4').astype(np.float64)
        if (ref.shape != (position['vocab_size'],) or got.shape != ref.shape
                or not np.isfinite(ref).all() or not np.isfinite(got).all()):
            raise ValueError('invalid logits')
        gold, winner = int(ref.argmax()), int(got.argmax())
        if gold != position['reference_token']:
            raise ValueError('reference winner mismatch')
        p, q = np.exp(ref - ref.max()), np.exp(got - got.max())
        p /= p.sum(); q /= q.sum()
        row = dict(index=position['index'], case=position['case'], step=position['step'],
                   post_reference_eos=position['case'] in ended,
                   official_token_id=gold, official_token=tokenizer.decode([gold], skip_special_tokens=False),
                   native_token_id=winner, native_token=tokenizer.decode([winner], skip_special_tokens=False),
                   top1_agrees=gold == winner,
                   official_token_native_rank=int((got > got[gold]).sum()) + 1,
                   equal_logit_tokens=int((got == got[gold]).sum()),
                   official_token_official_probability=float(p[gold]),
                   official_token_native_probability=float(q[gold]),
                   native_winner_probability=float(q[winner]),
                   native_winner_logit_gap=float(got[winner] - got[gold]),
                   candidate_sha256=saved['candidate_sha256'])
        rows.append(row)
        if gold == eos:
            ended.add(position['case'])
    groups = {}
    for name, subset in [('original_fixed_length', rows),
                         ('through_reference_eos', [r for r in rows if not r['post_reference_eos']])]:
        ranks = [r['official_token_native_rank'] for r in subset]
        groups[name] = dict(positions=len(subset), top1_agrees=sum(r['top1_agrees'] for r in subset),
                           within_rank={str(k): sum(x <= k for x in ranks) for k in (1, 2, 5, 10, 20, 100)},
                           mean_reciprocal_rank=sum(1/x for x in ranks)/len(ranks),
                           mismatches=[r['index'] for r in subset if not r['top1_agrees']])
    return dict(status='COMPLETE', candidate_revision=quality['candidate_revision'],
                teacher_manifest_sha256=sha(manifest_path), original_quality_sha256=sha(quality_path),
                tokenizer_sha256=sha(tokenizer_path), eos_token_id=eos,
                rank_definition='1 + number of strictly greater native logits; ties explicitly counted',
                scope='Saved teacher-forced positions, not sampled answers or correctness labels; original post-EOS rows retained but excluded from serving-like group',
                groups=groups, positions=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher', type=Path, required=True)
    parser.add_argument('--candidate-prefix', type=Path, required=True)
    parser.add_argument('--candidate-quality', type=Path, required=True)
    parser.add_argument('--tokenizer-json', type=Path, required=True)
    parser.add_argument('--eos-token-id', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.teacher, args.candidate_prefix, args.candidate_quality,
                     args.tokenizer_json, args.eos_token_id)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    for row in result['positions']:
        if not row['top1_agrees']:
            print(json.dumps(row, ensure_ascii=False))


if __name__ == '__main__':
    main()
