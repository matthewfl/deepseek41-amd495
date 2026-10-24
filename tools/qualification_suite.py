"""Fixed diverse 64K suite. Counts always use the serving tokenizer/chat template."""
import json
import math
from benchmark import fit_prompt, post

DIVERSE_64K = (
    ('systems',
     'This is a systems engineering notebook. Memory ownership, asynchronous disk reads, '
     'attention state, numerical precision and request scheduling interact during inference. '
     'Compare the tradeoffs carefully and describe practical ways to measure them.\n',
     'Explain the interactions in this notebook, with concrete examples and measurement methods. '
     'Develop a detailed analysis rather than a short summary.'),
    ('code',
     'Repository review notes for a document service. The Python API accepts a document_id and '
     'an expected_version. The SQL transaction reads the current version, checks authorization, '
     'writes a new immutable revision, and updates the current pointer. A retry may arrive after '
     'the client loses the response. Example: def update(document_id, expected_version, body): '
     'begin_transaction(); check_version(); insert_revision(body); commit(). Documentation says '
     'clients must supply an idempotency key and distinguish conflicts from transport failures.\n',
     'Review this code and documentation contract. Explain correctness risks, a robust API design, '
     'and useful tests. Give a detailed technical analysis.'),
    ('science',
     'Scientific field notes on lake ecosystems. Sunlight, water temperature, dissolved oxygen, '
     'nutrient supply and mixing influence algae and fish populations. Observers collect samples '
     'at several depths and times of day. Warm surface water may remain above a colder layer; '
     'a storm can mix the layers. Correlation between nutrient measurements and algal abundance '
     'does not by itself establish causation. Sampling uncertainty and seasonal cycles matter.\n',
     'Explain the mechanisms connecting these observations and propose experiments that distinguish '
     'competing explanations. Discuss uncertainty in a detailed scientific explanation.'),
    ('practical',
     'Community planning case notes. A library has a fixed annual budget, limited staff hours, '
     'and rooms shared by tutoring, quiet study and public meetings. Residents differ in work '
     'schedules, transport access and language needs. Renovation can improve access but closes '
     'some rooms temporarily. Surveys may overrepresent frequent visitors. Decisions should '
     'compare costs, timing, measurable benefits, fairness and reversible pilot projects.\n',
     'Reason through a practical plan for this library. Compare alternatives, state assumptions, '
     'and explain how to evaluate a reversible pilot. Give a detailed step-by-step rationale.'),
)
SUITE_OUTPUT_TOKENS = 256
SUITE_LABELS = ('cold64k', 'suite-code64k', 'suite-science64k', 'suite-practical64k')


def suite_definition():
    return {'name':'diverse64k','context_tokens_per_sequence':65536,
            'requested_output_tokens_per_sequence':SUITE_OUTPUT_TOKENS,
            'post_prefill_outputs_total':4*(SUITE_OUTPUT_TOKENS-1),
            'cached_followup_outputs':64,'cached_followup_in_aggregate':False,
            'prompts':[{'category':category,'label':label,'corpus':corpus,'task':task}
                       for (category,corpus,task),label in zip(DIVERSE_64K,SUITE_LABELS)]}


def fit_exact_suite_prompt(url, corpus, task, timeout=600, target=65536):
    # Reuse the existing native-tokenizer fitter, leaving a bounded suffix gap.
    base, _ = fit_prompt(url, target - 128, corpus, timeout)
    def count(text):
        with post(url + '/v1/messages/count_tokens',
                  {'model': 'ds41', 'messages': [{'role': 'user', 'content': text}],
                   'max_tokens': 1, 'temperature': 0, 'reasoning_effort': 'none'}, timeout) as response:
            return int(json.load(response)['input_tokens'])
    # A simple filler precedes the meaningful final task. Never substitute a
    # local tokenizer or accept an oversize context as an exact 64K sample.
    low, high = 0, 256
    while low <= high:
        middle = (low + high) // 2
        text = base + ' x' * middle + '\n\n' + task
        tokens = count(text)
        if tokens == target:
            return text, tokens
        if tokens < target:
            low = middle + 1
        else:
            high = middle - 1
    raise ValueError('native tokenizer could not construct exact suite context')


def aggregate_suite(requests):
    chosen = [r for r in requests if r.get('label') in SUITE_LABELS]
    labels = [r['label'] for r in chosen]
    if len(chosen) != 4 or set(labels) != set(SUITE_LABELS):
        raise ValueError('suite requires exactly one complete sample per fixed sequence')
    for r in chosen:
        if (r['actual_prompt_tokens'] != 65536 or r['committed_output_tokens'] != SUITE_OUTPUT_TOKENS
                or r['requested_output_tokens'] != SUITE_OUTPUT_TOKENS
                or r['prefilled_tokens'] != 65536 or r['cached_prefix_tokens'] != 0
                or not r['performance_sample_complete'] or not r['uncached_prompt']
                or not r['decode_sample_complete'] or not r['cold_prefill_sample_complete']
                or not math.isfinite(r['decode_s']) or r['decode_s'] <= 0
                or not math.isfinite(r['prefill_s']) or r['prefill_s'] <= 0):
            raise ValueError('invalid or incomplete exact 64K suite sample')
    decode_tokens = sum(r['committed_output_tokens'] - 1 for r in chosen)
    decode_s = sum(r['decode_s'] for r in chosen)
    prefill_tokens = sum(r['prefilled_tokens'] for r in chosen)
    prefill_s = sum(r['prefill_s'] for r in chosen)
    return {'name': 'diverse64k', 'sequence_count': 4, 'labels': list(SUITE_LABELS),
            'aggregation': 'sum post-prefill outputs / sum native decode seconds; cached followup excluded',
            'post_prefill_output_tokens': decode_tokens, 'decode_s': decode_s,
            'aggregate_decode_tokens_per_s': decode_tokens / decode_s,
            'arithmetic_mean_decode_tokens_per_s': sum((SUITE_OUTPUT_TOKENS - 1) / r['decode_s'] for r in chosen) / 4,
            'prefilled_tokens': prefill_tokens, 'prefill_s': prefill_s,
            'aggregate_prefill_tokens_per_s': prefill_tokens / prefill_s,
            'min_prefill_tokens_per_s': min(r['prefilled_tokens'] / r['prefill_s'] for r in chosen),
            'arithmetic_mean_prefill_tokens_per_s': sum(r['prefilled_tokens'] / r['prefill_s'] for r in chosen) / 4,
            'individual': [{k: r[k] for k in ('label', 'actual_prompt_tokens', 'committed_output_tokens',
                'post_prefill_decode_tokens_per_s', 'prefill_tokens_per_s', 'decode_s', 'prefill_s')}
                for r in chosen]}


def suite_target_flags(summary, decode_target, prefill_target):
    return (summary['aggregate_decode_tokens_per_s'] >= decode_target,
            summary['aggregate_prefill_tokens_per_s'] >= prefill_target
            and summary['min_prefill_tokens_per_s'] >= prefill_target)
