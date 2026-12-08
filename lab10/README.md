# Lab 10 - Deployment and MLOps, tasks 1-5

Student: Valeriia Khapilina, 73438.

This directory implements tasks 1-5. Monitoring, drift detection and retraining
policy (task 6), Docker and the final submission commit (task 7) are outside this
stage. CI demonstration commits are needed only to exercise task 5.

## Run

From the repository root (Python 3.11):

```bash
.venv/bin/python -m pip install -r lab10/requirements.txt
.venv/bin/python -m pytest lab10/tests -q
.venv/bin/python -m lab10.evaluate
.venv/bin/python -m uvicorn lab10.app:app --host 127.0.0.1 --port 8000 --workers 1
```

In another terminal:

```bash
curl http://127.0.0.1:8000/health
curl -H 'Content-Type: application/json' --data-binary @lab10/fixtures/request.json http://127.0.0.1:8000/predict
```

Interactive API documentation: <http://127.0.0.1:8000/docs>.
The server loads the checkpoint once per worker during startup, verifies its
SHA-256, enters evaluation mode, and serves CPU inference with one PyTorch thread.
An invalid/missing artifact fails startup. One worker is used in measurements.

## 1. Model and schema

The existing `lab07/results/runs/layerwise_25/model.pt` is reused without
retraining. It has the highest saved validation accuracy among the Lab 7 runs
(90.82%); model selection does not use the test set. Lab 7 full-test accuracy is
90.50%. `model_manifest.json` records its path, checksum and label order.

Request: `{"image": [[...28 numbers...], ...28 rows...]}`.
Values must be finite JSON numbers in [-1, 1], normalized exactly as in training:
`(uint8_pixel / 255 - 0.5) / 0.5`. The server casts to float32 and adds batch and
channel axes to obtain `[1, 1, 28, 28]`. Inputs are already normalized; no second
normalization occurs. Booleans, numeric strings, wrong shapes and extra fields
are rejected. Invalid bodies produce HTTP 400 with field locations and messages.

Response: `probabilities` contains 10 softmax probabilities in the Fashion-MNIST
label order in the manifest; `prediction` is their argmax (0-9), and `confidence`
is their maximum. `/health` confirms startup completed.

## 3. Tests and regression fixture

Unit tests exercise dtype, training-scale preservation, shape, finite values and
range. API tests cover invalid JSON, nonfinite pixels, invalid types, output parity
with the original Lab 7 model, and loading exactly once per application lifespan.
The regression test sends all fixed 1000 images through TestClient and checks the
accuracy plus probability invariants. It never downloads data or skips missing
fixtures. The checkpoint and fixture have integrity checks.

The fixture is a seeded sample of the official Fashion-MNIST test split, selected
before evaluation. `fixtures/manifest.json` specifies the sampling algorithm and
SHA-256. It is committed for network-independent CI. To rebuild from the local
full dataset only: `.venv/bin/python -m lab10.prepare`.

**Lab 8 is not available.** The provisional threshold is Lab 7 full-test accuracy
minus 0.02 = **0.885**. This follows the requested 2 percentage point margin but
cannot satisfy the reference to Lab 8 until that lab exists. Replace the manifest
threshold and its provenance when Lab 8 is complete; do not lower it based on a
failing regression result.

## 4. Load testing

Stop other heavy workloads, then run:

```bash
.venv/bin/python -m lab10.benchmark
```

The script measures 2000 offline iterations after 100 warmup calls, then starts a
separate Uvicorn process and runs Locust sequentially at 1, 10, 50 and 100 users.
Each run lasts 33 seconds including spawning; statistics reset 3 seconds after
all users spawn. Each user issues one request at a time without think time,
rotating through 32 real test images. Raw Locust CSVs and logs are retained under
`results/load/`. p50/p95/p99 are Locust histogram estimates in milliseconds.
`results/load_test.csv` contains the last periodic CSV snapshot after warmup
(final console totals may include additional drained requests) and `benchmark_environment.json`
records the setup. Increase `--seconds` for longer measurements.

**Lab 9 is not available.** `results/offline.csv` is a new local baseline, not a
Lab 9 result. It reports forward-only and preprocessing + forward + softmax +
list conversion separately. The API also pays JSON, HTTP, thread-pool and queue
costs. Client and server share the same host, so the load generator competes for
CPU. The user count is closed-loop concurrency, not a guaranteed number of
simultaneous PyTorch calls. These short runs demonstrate behavior, not production
capacity or an SLO guarantee. Locust reported >90% client CPU at 10, 50 and
100 users in the recorded run; these levels are limited by the load generator
as well as the shared host. See the report for the full limitation.

## 5. Continuous integration

`.github/workflows/lab10.yml` installs CPU PyTorch and lab-specific dependencies,
then runs the unit, API and regression suite on **every push**, pull request or
manual dispatch. JUnit output is uploaded even if tests fail. The model and fixed
fixture are in Git; CI needs no Fashion-MNIST download or training run.

The demonstration uses a separate `codex/` branch. One commit deliberately raises
`regression_threshold` to 1.0, making the real accuracy assertion fail. A following
commit restores 0.885. The default branch is not changed. Actual run URLs and
conclusions are recorded in `results/ci_evidence.json` when verified.

## Evidence and sources

- `results/report.md`: measured results and limitations.
- `results/regression.json`, `pytest.xml`: local test evidence.
- `results/offline.csv`, `load_test.csv`, `load/`: performance evidence.
- `results/ci_evidence.json`: actual GitHub Actions run status and URLs.
- FastAPI lifespan: <https://fastapi.tiangolo.com/advanced/events/>.
- Locust 2.28 headless runs: <https://docs.locust.io/en/2.28.0/running-without-web-ui.html>.
