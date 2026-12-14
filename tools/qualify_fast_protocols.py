#!/usr/bin/env python3
"""Opt-in streamed text, reasoning and tool round trips for shared DS41 aliases."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

from qualify_fast_profiles import MODELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8143')
    parser.add_argument('--model', choices=MODELS, action='append',
                        help='test only selected aliases (default: all aliases)')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = {'started': time.time(), 'url': args.url, 'requests': []}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        temporary = args.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, indent=2) + '\n')
        temporary.replace(args.output)

    def run(model, phase, messages, **options):
        body = dict(model=model, messages=messages, temperature=0, max_tokens=256,
                    stream=True, stream_options={'include_usage': True}, thinking=False)
        body.update(options)
        request = Request(args.url + '/v1/chat/completions',
                          data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        record = {'model': model, 'phase': phase, 'content': '', 'reasoning': '',
                  'tool_calls': {}, 'usage': None, 'done': False, 'payload_events': 0}
        started = time.monotonic()
        with urlopen(request, timeout=600) as response:
            for raw in response:
                line = raw.decode().strip()
                if not line.startswith('data:'):
                    continue
                data = line[5:].strip()
                if data == '[DONE]':
                    record['done'] = True
                    break
                event = json.loads(data)
                assert not event.get('error'), event
                assert event.get('model', model) == model, event
                if event.get('usage'):
                    record['usage'] = event['usage']
                for choice in event.get('choices', []):
                    delta = choice.get('delta', {})
                    record['content'] += delta.get('content') or ''
                    record['reasoning'] += delta.get('reasoning_content') or ''
                    if any(delta.get(key) for key in ('content', 'reasoning_content', 'tool_calls')):
                        record['payload_events'] += 1
                    for call in delta.get('tool_calls', []):
                        merged = record['tool_calls'].setdefault(str(call['index']),
                            {'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}})
                        if call.get('id'):
                            merged['id'] = call['id']
                        for key in ('name', 'arguments'):
                            merged['function'][key] += call.get('function', {}).get(key) or ''
        record['wall_seconds'] = time.monotonic() - started
        result['requests'].append(record)
        save()
        assert record['done'] and record['usage'] and record['payload_events'], record
        return record

    try:
        for model in args.model or MODELS:
            text = run(model, 'stream_text', [{'role': 'user', 'content': 'What is 6 times 7? Answer briefly.'}])
            assert '42' in text['content'], text
            reasoning = run(model, 'stream_reasoning', [{'role': 'user', 'content':
                'A box has 3 red and 2 blue balls. Two are drawn without replacement. What is the probability both are red? Give the answer as a fraction.'}],
                thinking=True, reasoning_effort='low', max_tokens=512)
            assert reasoning['reasoning'].strip() and reasoning['content'].strip(), reasoning
            tools = [{'type': 'function', 'function': {'name': 'lookup_status',
                'description': 'Look up the current status of a named project.',
                'parameters': {'type': 'object', 'properties': {'project': {'type': 'string'}},
                               'required': ['project'], 'additionalProperties': False}}}]
            messages = [{'role': 'user', 'content': 'Use lookup_status to check project Atlas.'}]
            tool = run(model, 'stream_tool', messages, tools=tools,
                       tool_choice='auto')
            calls = list(tool['tool_calls'].values())
            assert len(calls) == 1 and calls[0]['id'], tool
            assert calls[0]['function']['name'] == 'lookup_status', tool
            assert json.loads(calls[0]['function']['arguments'])['project'].lower() == 'atlas', tool
            follow = run(model, 'tool_continuation', messages +
                [{'role': 'assistant', 'content': tool['content'] or None, 'tool_calls': calls},
                 {'role': 'tool', 'tool_call_id': calls[0]['id'], 'content': '{"status":"ready","open_tasks":3}'}],
                tools=tools, tool_choice='none')
            assert 'ready' in follow['content'].lower() and not follow['tool_calls'], follow
            print(model, 'streaming, reasoning and tool continuation passed', flush=True)
        result['completed'] = time.time()
        save()
    except Exception as error:
        result['error'] = repr(error)
        save()
        raise


if __name__ == '__main__':
    main()
