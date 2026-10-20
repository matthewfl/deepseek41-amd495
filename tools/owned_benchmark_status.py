"""Recognize explicit terminal records, never a merely existing progress file."""
import json

TERMINAL = {'FAILED', 'COMPLETED', 'DEADLINE_LIMITED', 'TERMINAL', 'STOPPED'}


def benchmark_record_terminal(path):
    try:
        with path.open('rb') as source:
            raw = source.read((16 << 20) + 1)
        if len(raw) > 16 << 20:
            return False
        try:
            record = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            # A campaign JSONL file is live until its FINAL complete line is
            # an explicit terminal event. Never skip an incomplete trailing row.
            if not raw.endswith(b'\n') or not raw.strip():
                return False
            record = json.loads(raw.splitlines()[-1])
            if not isinstance(record, dict) or record.get('kind') != 'terminal':
                return False
        if not isinstance(record, dict):
            return False
        status = record.get('status')
        return isinstance(status, str) and (status in TERMINAL or status.startswith('PASS_'))
    except (OSError, ValueError, UnicodeDecodeError):
        return False
