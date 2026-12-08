# Lab 10 - Deployment and MLOps: tasks 1-5

Student: Valeriia Khapilina, 73438. Date: 2026-12-08.

## 1. Model artifact and input/output contract

The selected checkpoint is `lab07/results/runs/layerwise_25/model.pt`.
It has the highest saved validation accuracy in Lab 7 (90.82%), with 90.50%
accuracy on the full 10,000-image test split. Selection used validation results.
The artifact SHA-256 and class order are recorded in `../model_manifest.json`.
No retraining was performed for this deployment.

Input is one 28x28 grayscale image, normalized by `(pixel/255 - 0.5)/0.5`
to [-1,1]. JSON numbers are validated and converted to float32. The internal
shape is [1,1,28,28]. Output is 10 softmax probabilities in Fashion-MNIST class
order, plus the predicted class index and its confidence.

## 2. FastAPI inference service

`../app.py` provides POST `/predict` and GET `/health`. The CPU checkpoint is
loaded once per application startup (one worker in our benchmark), verified by
SHA-256 and switched to eval mode. Inference disables autograd. The serving CNN
has no training dependencies or import-time model load.

The API rejects incorrect dimensions, out-of-range values, NaN/Inf, booleans,
numeric strings, missing images, extra fields and malformed JSON with HTTP 400.
Error details contain locations and readable messages without echoing the image.

## 3. Unit, API and regression tests

Local pytest: **28 passed** (`pytest.xml`). The suite checks preprocessing,
invalid requests, original-checkpoint probability parity, loading once at
startup, and refusing a corrupted artifact. The fixed-1000 regression test
sends every image through TestClient, also verifying probability invariants.

Regression result: **910/1000 = 91.00%**, threshold **88.50%**, PASS (`regression.json`).

The fixture is a seeded sample from the official Fashion-MNIST test split.
It was fixed before evaluation and is committed with its sampling metadata and
SHA-256. Tests do not require a dataset download or skip regression checks.

**Unmet dependency on Lab 8:** Lab 8 has not been completed. The temporary
threshold is Lab 7 full-test accuracy minus 0.02 = 0.885. The requested Lab 8
threshold must replace this value once that model is available. The measured
91.0% on this 1000-image subset is not a new full-test or Lab 8 accuracy.

## 4. Offline and Locust load measurements

Environment: macOS ARM64, Python 3.11.8, PyTorch 2.3.1, Locust 2.28.0;
CPU, one Uvicorn worker, one PyTorch inference thread. Client and server ran in
separate processes on the same laptop using loopback HTTP. Each load stage used
33 seconds total and reset statistics 3 seconds after all users were spawned.
There was no think time; users rotated through 32 fixed real test images.

### Offline measurements

After 100 forward warmups, 2000 iterations of each mode were timed with
`perf_counter_ns`. Forward-only excludes preprocessing, softmax and serialization.
The second mode includes preprocessing, forward, softmax and conversion to a
Python list; it excludes JSON and HTTP.

| Mode | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|
| forward_only | 0.2149 | 0.2233 | 0.2525 |
| preprocess_and_probabilities | 0.2319 | 0.2437 | 0.2708 |

### Online measurements

Values below come from the last periodic Locust CSV snapshot after warmup.
CSV collection precedes shutdown/draining; final console totals in `.log` files
may be slightly higher. Percentiles use Locust's rounded response-time histogram.

| Users | Requests | Failures | req/s | p50 ms | p95 ms | p99 ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16939 | 0 | 583.91 | 2 | 2 | 3 |
| 10 | 27352 | 0 | 941.44 | 8 | 18 | 30 |
| 50 | 17252 | 0 | 586.00 | 56 | 160 | 260 |
| 100 | 23491 | 0 | 801.10 | 99 | 170 | 240 |

All measured requests succeeded. At one user the HTTP median was 2 ms compared
with 0.232 ms for local preprocessing + inference + probabilities (about 8.6x).
This difference includes Python list/JSON conversion, HTTP, thread-pool scheduling
and validation. At 100 users the median rose to 99 ms and p95 to 170 ms as requests
competed for execution and queued.

**Measurement limitation:** Locust reported >90% load-generator CPU at 10, 50 and
100 users. Therefore throughput and tail percentiles at these levels reflect a
CPU-limited client sharing a laptop with the server, not isolated server capacity.
The non-monotonic throughput (50 vs 100 users) must not be interpreted as scaling
improvement. To assess capacity, repeat longer runs from a separate machine or
with distributed load generation. These runs demonstrate the lab's concurrency
levels but do not establish production performance guarantees.

**Unmet dependency on Lab 9:** Lab 9 has not been completed. `offline.csv` is a
new local baseline. No values are presented as Lab 9 results. The requested Lab 9
comparison remains pending until that lab exists.

## 5. GitHub Actions

`../../.github/workflows/lab10.yml` installs CPU PyTorch and lab-specific
dependencies, runs the complete test suite on every push and pull request, and
uploads JUnit output even on failure. All test inputs and the checkpoint are
versioned. Manual dispatch is also supported.

Demonstration branch: `codex/lab10-deployment-20261208`.
The first commit deliberately sets the regression threshold to 1.0. The next
commit restores the working 0.885 threshold. Actual CI conclusions and links
will be recorded in `ci_evidence.json` after verification. Main is unchanged.

## Scope and reproducibility

See `../README.md` for commands and `defense_ru.md` for an oral-defense explanation.
Tasks 6 and 7 are outside this stage; the CI branch commits serve task 5 only.
The service has no request logging, drift detection or retraining policy yet.

API lifecycle implementation follows the [FastAPI lifespan documentation](https://fastapi.tiangolo.com/advanced/events/).
Load execution uses [Locust 2.28 headless runs](https://docs.locust.io/en/2.28.0/running-without-web-ui.html).
