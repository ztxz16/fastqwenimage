"""Sequential same-GPU HTTP comparison. Uses Python standard library only."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import statistics
import subprocess
import time
import urllib.request
import urllib.error
import uuid

PROMPT = ("Studio product photograph of a single mint-green retro instant camera, with a large circular "
          "black and silver lens and a little orange shutter button, on a pale cream plinth against "
          "a warm peach seamless backdrop. Three quarter view from slightly above, a soft shadow to "
          "the right, crisp tactile detail, simple elegant composition, no lettering.")
EDIT = ("Change only the mint green body of this instant camera to vivid coral red. Keep the black "
        "and silver lens, orange shutter button, perspective, lighting, plinth and peach background.")


def multipart(fields, png):
    tag = uuid.uuid4().hex
    parts = []
    for key, value in fields.items():
        parts.append(f'--{tag}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode())
    parts.extend([f'--{tag}\r\nContent-Disposition: form-data; name="image"; filename="ref.png"\r\n'
                  'Content-Type: image/png\r\n\r\n'.encode(), png, f'\r\n--{tag}--\r\n'.encode()])
    return b''.join(parts), 'multipart/form-data; boundary=' + tag


def measure(executable, model, out):
    out.mkdir()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    base = f'http://127.0.0.1:{port}'
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(path, *, data=None, kind='application/json'):
        req = urllib.request.Request(base + path, data=data, headers={'Content-Type': kind})
        with opener.open(req, timeout=600) as response:
            return response.read()

    cmd = [executable, '--model', str(model), '--devices', '0', '--port', str(port),
           '--host', '127.0.0.1', '--output', str(out/'jobs')]
    samples = []
    with (out/'server.log').open('w') as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 900
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError('Server exited during startup')
                try:
                    if json.loads(request('/health'))['status'] == 'ready':
                        break
                except urllib.error.HTTPError as error:
                    if error.code != 503 or json.loads(error.read())['status'] != 'loading':
                        raise
                except urllib.error.URLError:
                    pass
                time.sleep(0.25)
            else:
                raise TimeoutError('Server readiness')
            first = None
            for i, name in enumerate(['first', 'warm1', 'warm2', 'warm3', 'edit']):
                fields = dict(prompt=EDIT if name == 'edit' else PROMPT, seed=218+i,
                              num_inference_steps=40, size='1024x1024')
                if name == 'edit':
                    body, content_type = multipart(fields, first)
                else:
                    body, content_type = json.dumps(fields).encode(), 'application/json'
                started = time.monotonic()
                job = json.loads(request('/v1/images/jobs', data=body, kind=content_type))
                while job['status'] not in ('completed', 'failed', 'cancelled'):
                    if time.monotonic() - started > 900:
                        raise TimeoutError(job)
                    time.sleep(0.05)
                    job = json.loads(request('/v1/images/jobs/' + job['id']))
                if job['status'] != 'completed':
                    raise RuntimeError(job)
                png = request('/v1/images/files/' + job['id'] + '.png')
                elapsed = time.monotonic() - started
                if not png.startswith(b'\x89PNG\r\n\x1a\n') or png[16:24] != bytes.fromhex('0000040000000400'):
                    raise RuntimeError('Expected 1024x1024 PNG')
                if first is None:
                    first = png
                (out/(name + '.png')).write_bytes(png)
                samples.append(dict(case=name, seed=fields['seed'], seconds=elapsed,
                                    sha256=hashlib.sha256(png).hexdigest()))
                print(out.name, name, round(elapsed, 4), flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    return samples


def main():
    parser = argparse.ArgumentParser()
    for key in ['reference', 'binary', 'model', 'output']:
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir()
    report = {}
    for name, exe in [('fastllm', args.reference), ('fastqwenimage', args.binary)]:
        rows = measure(exe.resolve(), args.model.resolve(), args.output/name)
        report[name] = rows
        report[name + '_warm_median_s'] = statistics.median(x['seconds'] for x in rows[1:4])
        (args.output/'comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    for old, new in zip(report['fastllm'], report['fastqwenimage']):
        if old['sha256'] != new['sha256']:
            raise SystemExit('PNG mismatch ' + old['case'])
    print('PASS all PNG files byte identical')


if __name__ == '__main__':
    main()
