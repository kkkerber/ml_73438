"""Offline timings and real Locust runs against a separate single-worker server."""
import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import urllib.request

import numpy as np
import torch

from lab10.evaluate import load_fixture
from lab10.model import load_model
from lab10.preprocessing import preprocess

LAB = Path(__file__).resolve().parent
ROOT = LAB.parent
OUT = LAB / 'results'


def offline():
    torch.set_num_threads(1)
    model = load_model()
    images, _ = load_fixture()
    tensors = [preprocess(image) for image in images[:32]]
    samples = {'forward_only': [], 'preprocess_and_probabilities': []}
    with torch.inference_mode():
        for i in range(100):
            model(tensors[i % 32])
        for i in range(2000):
            j = i % 32
            started = time.perf_counter_ns()
            model(tensors[j])
            samples['forward_only'].append((time.perf_counter_ns() - started) / 1e6)
            started = time.perf_counter_ns()
            model(preprocess(images[j])).softmax(1)[0].tolist()
            samples['preprocess_and_probabilities'].append((time.perf_counter_ns() - started) / 1e6)
    rows = [dict(mode=name, samples=len(values), **{f'p{p}_ms': float(np.percentile(values, p)) for p in (50, 95, 99)})
            for name, values in samples.items()]
    write_csv(OUT / 'offline.csv', rows)
    return rows


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seconds', type=int, default=33, help='Includes spawning and 3s warmup')
    parser.add_argument('--port', type=int, default=8010)
    args = parser.parse_args()
    if args.seconds < 15:
        parser.error('Use at least 15 seconds per concurrency')
    OUT.mkdir(exist_ok=True)
    (OUT / 'load').mkdir(exist_ok=True)
    base = offline()
    host = f'http://127.0.0.1:{args.port}'
    # Refuse to measure an unrelated server already bound to this port.
    import socket
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', args.port))
    with (OUT / 'server.log').open('w') as log:
        process = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'lab10.app:app', '--host', '127.0.0.1',
                                    '--port', str(args.port), '--workers', '1', '--no-access-log'], cwd=ROOT, stdout=log, stderr=log)
        try:
            for _ in range(200):
                if process.poll() is not None:
                    raise RuntimeError('Inference server exited; see results/server.log')
                try:
                    with urllib.request.urlopen(host + '/health', timeout=1) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(.1)
            else:
                raise TimeoutError('Server startup timed out')
            rows = []
            for users in (1, 10, 50, 100):
                prefix = OUT / 'load' / f'users_{users}'
                command = [sys.executable, '-m', 'locust', '-f', str(LAB / 'locustfile.py'), '--headless',
                           '--host', host, '--users', str(users), '--spawn-rate', str(users),
                           '--run-time', f'{args.seconds}s', '--stop-timeout', '10', '--only-summary',
                           '--csv', str(prefix), '--csv-full-history']
                print(f'Locust: {users} users, {args.seconds}s (3s warmup excluded)', flush=True)
                with prefix.with_suffix('.log').open('w') as output:
                    subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                                   timeout=args.seconds + 40, check=True)
                with Path(str(prefix) + '_stats.csv').open() as stream:
                    stats = next(row for row in csv.DictReader(stream) if row['Name'] == '/predict')
                row = dict(users=users, requests=int(stats['Request Count']), failures=int(stats['Failure Count']),
                           rps=float(stats['Requests/s']), p50_ms=float(stats['50%']),
                           p95_ms=float(stats['95%']), p99_ms=float(stats['99%']))
                if row['requests'] < 100:
                    raise RuntimeError('Insufficient requests for useful percentile estimates')
                row['p50_vs_offline_total'] = row['p50_ms'] / base[1]['p50_ms']
                rows.append(row)
                write_csv(OUT / 'load_test.csv', rows)
                print(row, flush=True)
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    metadata = dict(utc=datetime.now(timezone.utc).isoformat(), platform=platform.platform(),
                    python=platform.python_version(), torch=torch.__version__,
                    locust=importlib.metadata.version('locust'), workers=1, torch_threads=1,
                    duration_seconds=args.seconds, warmup_seconds=3, users=[1, 10, 50, 100],
                    topology='Server and Locust on the same host, separate processes, loopback HTTP',
                    workload='Closed loop, no think time, 32 rotating fixed Fashion-MNIST images',
                    percentiles='Locust rounded histogram; includes HTTP, serialization and queuing',
                    summary_source='Last periodic CSV snapshot after warmup, before final request draining',
                    load_generator_cpu_warning_users=[n for n in (1, 10, 50, 100)
                        if 'CPU usage above 90%' in (OUT / 'load' / f'users_{n}.log').read_text()],
                    lab09_comparison='UNAVAILABLE: Lab 9 not done; offline.csv is a new local baseline')
    (OUT / 'benchmark_environment.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
