#!/usr/bin/env python3
"""Small real-HTTP image screen and encoder residency check; no model startup."""
from __future__ import annotations
import argparse, base64, json, re, struct, time, urllib.request, urllib.error, zlib
from pathlib import Path


def image_url(color, letters=False):
    width = height = 512
    rgb = {'red': (235, 20, 20), 'blue': (20, 35, 235), 'green': (20, 195, 35)}[color]
    glyphs = ['10001011111', '10001000001', '10010000010',
              '11100000100', '10010001000', '10001010000', '10001100000']
    data = bytearray()
    for y in range(height):
        data.append(0)
        for x in range(width):
            if letters:
                gx, gy = (x - 91) // 30, (y - 151) // 30
                ink = 0 <= gx < 11 and 0 <= gy < 7 and glyphs[gy][gx] == '1'
                pixel = (0, 0, 0) if ink else (255, 255, 255)
            else:
                pixel = rgb if (x - 256) ** 2 + (y - 256) ** 2 <= 180 ** 2 else (255, 255, 255)
            data.extend(pixel)
    def chunk(kind, payload):
        return struct.pack('>I', len(payload)) + kind + payload + struct.pack('>I', zlib.crc32(kind + payload))
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
    png += chunk(b'IDAT', zlib.compress(data)) + chunk(b'IEND', b'')
    return 'data:image/png;base64,' + base64.b64encode(png).decode()


def request(base, path, payload=None, timeout=120):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(base + path, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8142')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--idle-seconds', type=float, default=65)
    args = parser.parse_args()
    result = {'before': request(args.url, '/metrics'), 'cases': []}
    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
    save()
    def ask(name, text, urls, expected):
        content = [{'type': 'text', 'text': text}]
        content += [{'type': 'image_url', 'image_url': {'url': url}} for url in urls]
        start = time.monotonic()
        try:
            reply = request(args.url, '/v1/chat/completions', {
                'model': 'ds41', 'messages': [{'role': 'user', 'content': content}],
                'temperature': 0, 'max_tokens': 24, 'reasoning_effort': 'none'})
        except Exception as error:
            detail = error.read().decode(errors='replace') if isinstance(error, urllib.error.HTTPError) else str(error)
            result['cases'].append({'name': name, 'pass': False, 'error': detail,
                                    'seconds': time.monotonic() - start})
            result['screen_pass'] = False
            save()
            raise
        elapsed = time.monotonic() - start
        answer = reply['choices'][0]['message'].get('content', '') or ''
        positions = [re.search(r'\b' + re.escape(word) + r'\b', answer.lower()) for word in expected]
        matches = all(positions) and [p.start() for p in positions] == sorted(p.start() for p in positions)
        result['cases'].append({'name': name, 'expected': expected, 'answer': answer,
                                'pass': matches, 'seconds': elapsed, 'usage': reply.get('usage')})
        save()
        print(name, round(elapsed, 3), repr(answer), 'PASS' if matches else 'FAIL', flush=True)
    red, blue, green = (image_url(c) for c in ['red', 'blue', 'green'])
    question = 'What color is the large circle? Reply with just the color name.'
    ask('red-circle', question, [red], ['red'])
    ask('blue-circle-same-text', question, [blue], ['blue'])
    ask('green-circle', question, [green], ['green'])
    ask('two-images', 'Name the circle colors in image order. Reply with just the two colors.', [red, blue], ['red', 'blue'])
    ask('ocr', 'Read the two printed characters. Reply with just those characters.', [image_url('red', letters=True)], ['k7'])
    result['after_images'] = request(args.url, '/metrics')
    # Confirm ordinary text still works after image prefill and image-slot release.
    ask('text-regression', 'What is 2 + 3? Reply with just the number.', [], ['5'])
    if args.idle_seconds > 0:
        time.sleep(args.idle_seconds)
        result['after_idle'] = request(args.url, '/metrics')
        ask('reload-after-idle', question, [blue], ['blue'])
        result['after_reload'] = request(args.url, '/metrics')
    result['passed'] = sum(case['pass'] for case in result['cases'])
    result['total'] = len(result['cases'])
    def vision(metrics):
        return metrics.get('backend', {}).get('vision', {})
    initial, warm = vision(result['before']), vision(result['after_images'])
    checks = {'enabled': bool(initial.get('enabled')), 'lazy_start': initial.get('resident_weight_bytes') == 0,
              'loaded_on_image': warm.get('resident_weight_bytes', 0) > 0 and warm.get('loads', 0) > initial.get('loads', 0)}
    if args.idle_seconds > 0:
        idle, reloaded = vision(result['after_idle']), vision(result['after_reload'])
        checks['idle_unloaded'] = idle.get('resident_weight_bytes') == 0 and idle.get('unloads', 0) > warm.get('unloads', 0)
        checks['reloaded'] = reloaded.get('resident_weight_bytes', 0) > 0 and reloaded.get('loads', 0) > warm.get('loads', 0)
    result['residency_checks'] = checks
    # OCR is a small model-quality probe, not a transport/residency exemption:
    # every other functional case must pass, including order and text regression.
    result['screen_pass'] = (all(checks.values())
                            and all(c['pass'] for c in result['cases'] if c['name'] != 'ocr'))
    save()
    print('Screen', result['passed'], '/', result['total'], 'residency', checks, flush=True)
    if not result['screen_pass']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
