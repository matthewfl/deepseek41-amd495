"""CPU-only checks: reject serial queuing and exercise real SSE parsing."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

tool = Path(__file__).with_name('check_concurrent_streams.py')
spec = importlib.util.spec_from_file_location('streams', tool)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert not module.assess([
    dict(events=[.1, .2], ended=.3, done=True),
    dict(events=[.4, .5], ended=.6, done=True)], 2, 1)['passed']
assert not module.assess([dict(events=[.1, 5], ended=6, done=True)], 2, 1)['passed']
assert not module.assess([dict(events=[.1, .2], ended=.3, done=False)], 2, 1)['passed']

barrier = threading.Barrier(2)
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        assert body['stream']
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        barrier.wait(timeout=3)
        for index in range(4):
            chunk = {'choices': [{'delta': {'content': str(index)}}]}
            self.wfile.write(b'data: ' + json.dumps(chunk).encode() + b'\n\n')
            self.wfile.flush()
            time.sleep(.02)
        self.wfile.write(b'data: [DONE]\n\n')
        self.wfile.flush()

server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
thread = threading.Thread(target=server.serve_forever, daemon=True)
thread.start()
try:
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary)/'result.json'
        subprocess.run([sys.executable, str(tool), '--run-http', '--streams', '2',
            '--base', f'http://127.0.0.1:{server.server_port}', '--seconds', '5',
            '--minimum-events', '2', '--maximum-gap', '1', '--output', str(output)], check=True, timeout=8)
        result = json.loads(output.read_text())
        assert result['assessment']['passed']
        assert all(len(row['events']) == 4 for row in result['streams'])
finally:
    server.shutdown()
    server.server_close()
    thread.join()
print('PASS serial queue/stall/missing DONE rejected; actual concurrent local SSE parsed and retained')
