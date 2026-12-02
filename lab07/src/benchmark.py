"""Rebenchmark completed models in shuffled rounds without intervening training."""
import json

import numpy as np
import pandas as pd
import torch

from compression import OUT, SEED, measure_latency, reload_model


def main():
    config = json.loads((OUT / 'config.json').read_text())
    threads = config['threads']
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    frame = pd.read_csv(OUT / 'summary.csv')
    if len(frame) != 17:
        raise RuntimeError('Finish all 17 experiments before benchmarking.')
    initial_path = OUT / 'initial_summary.csv'
    if not initial_path.exists():
        frame.to_csv(initial_path, index=False)
    models = {name: reload_model(OUT / 'runs' / name / 'model.pt') for name in frame.name}
    rng = np.random.default_rng(SEED)
    rounds = []
    for repetition in range(1, 4):
        for name in rng.permutation(frame.name.to_numpy()):
            timing = measure_latency(models[name], threads)
            rounds.append(dict(name=name, repetition=repetition, order_in_round=(len(rounds) % 17) + 1, **timing))
        pd.DataFrame(rounds).to_csv(OUT / 'latency_rounds.csv', index=False)
        print(f'Benchmark round {repetition}/3 completed', flush=True)
    measurements = pd.DataFrame(rounds)
    for batch in (1, 128):
        frame[f'latency_b{batch}_calls_per_measurement'] = frame[f'latency_b{batch}_calls_per_measurement'].astype(str)
    for name in frame.name:
        selected = measurements[measurements.name == name]
        row_path = OUT / 'runs' / name / 'summary.json'
        row = json.loads(row_path.read_text())
        row['benchmark_rounds'] = 3
        for batch in (1, 128):
            prefix = f'latency_b{batch}'
            medians = selected[f'{prefix}_ms'].to_numpy()
            row[f'{prefix}_ms'] = float(np.median(medians))
            # Retain median within-round IQR as well as range of round medians.
            row[f'{prefix}_iqr_ms'] = float(selected[f'{prefix}_iqr_ms'].median())
            row[f'{prefix}_round_min_ms'] = float(medians.min())
            row[f'{prefix}_round_max_ms'] = float(medians.max())
            row[f'{prefix}_measurements'] = int(selected[f'{prefix}_measurements'].sum())
            row[f'{prefix}_calls_per_measurement'] = 'see latency_rounds.csv'
        for watts in (10, 20, 40):
            row[f'estimated_mj_per_sample_at_{watts}w'] = row['latency_b1_ms'] * watts
        row_path.write_text(json.dumps(row, indent=2))
        for key, value in row.items():
            frame.loc[frame.name == name, key] = value
    frame.to_csv(OUT / 'summary.csv', index=False)
    print('Updated summary with median of three shuffled-round latency medians.')


if __name__ == '__main__':
    main()
