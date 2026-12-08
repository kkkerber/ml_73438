"""Closed-loop POST load, 32 rotating images, no think time; 3s warmup excluded."""
from pathlib import Path

import gevent
import numpy as np
from locust import HttpUser, constant, events, task

with np.load(Path(__file__).with_name('fixtures') / 'regression_1000.npz', allow_pickle=False) as fixture:
    images = (fixture['images'][:32].astype(np.float32) / 255 - .5) / .5
PAYLOADS = [{'image': image.tolist()} for image in images]


@events.spawning_complete.add_listener
def warmup_complete(user_count, **kwargs):
    def reset():
        gevent.sleep(3)
        environment.stats.reset_all()
    gevent.spawn(reset)


@events.init.add_listener
def capture_environment(environment, **kwargs):
    globals()['environment'] = environment


class Predictor(HttpUser):
    wait_time = constant(0)

    def on_start(self):
        self.index = 0

    @task
    def predict(self):
        payload = PAYLOADS[self.index % len(PAYLOADS)]
        self.index += 1
        with self.client.post('/predict', json=payload, name='/predict', catch_response=True) as response:
            if response.status_code == 200:
                try:
                    result = response.json()
                    if len(result['probabilities']) != 10:
                        response.failure('Expected 10 class probabilities')
                except (ValueError, KeyError, TypeError):
                    response.failure('Invalid prediction response')
