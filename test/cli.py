"""Model-free input validation for the installed command names."""
import subprocess
import sys

server, generate = sys.argv[1:]


def run(exe, *args, expect='', success=False):
    result = subprocess.run([exe, *args], text=True, capture_output=True, timeout=10)
    assert (result.returncode == 0) == success, result
    assert expect in result.stderr + result.stdout, result


for target in (server, generate):
    run(target, '--help', expect='fastqwenimage', success=True)
    run(target, '--unknown', 'x', expect='unknown argument')
    run(target, '--devices', '2,2', expect='duplicate CUDA device')
run(server, '--model', '.', '--port', '8008abc', expect='invalid value')
run(server, '--model', '.', '--port', '65536', expect='invalid port')
run(server, '--model', '.', '--host', '0.0.0.0', expect='--api-key-file')
run(server, '--model', '.', '--api-key-file', 'no-such-key', expect='key file')
run(generate, '--model', '.', '--prompt', '   ', expect='prompt')
run(generate, '--model', '.', '--width', '1023', expect='dimensions')
run(generate, '--model', '.', '--seed', '-1', expect='invalid value')
run(generate, '--model', '.', '--steps', '4294967297', expect='invalid value')
run(generate, '--model', '.', '--steps', '1', expect='dimensions')
