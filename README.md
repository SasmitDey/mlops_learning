# MLOps Project: Predicting Hourly Bike Rentals in Seoul

This guide takes a small machine learning model from a CSV file to a monitored, automatically retrained service running on Kubernetes. Follow the parts in order. Each part says what you are doing, the steps, and what you should see when it works.

The model is small and quick to train. Most of the work is in the parts around it: versioning, tracking, packaging, deployment, monitoring and retraining.

---

## 1. What are we predicting?

**The number of bikes rented in Seoul's public bike-sharing system during a given hour.**

You give the model the hour of day, the day of the week, whether it is a public holiday, and the weather for that hour (temperature, humidity, wind, visibility, dew point, sunshine, rain, snow). It returns one number: the expected count of bikes rented in that hour.

This is a regression problem (the answer is a number, not a category). It is a useful question in practice, because a bike-sharing operator needs the right number of bikes in the right place at the right time.

Example request and answer:

```
Input:   8 a.m., Tuesday, not a holiday, 15 C, 50% humidity, light wind, dry
Output:  a single number, the expected count of bikes rented that hour
```

---

## 2. The dataset

**Seoul Bike Sharing Demand**, from the UCI Machine Learning Repository. Real data, not synthetic.

- Page and download: https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand
- Size: 8,760 rows (one row per hour, 1 December 2017 to 30 November 2018), 14 columns, no missing values
- License: Creative Commons Attribution 4.0. Credit: *Seoul Bike Sharing Demand* (2020), UCI Machine Learning Repository, https://doi.org/10.24432/C5F62R

Download the zip from the page, extract it, and you get `SeoulBikeData.csv`.

### Columns after preparation

| Column | Meaning |
|---|---|
| `datetime` | Date and hour of the record |
| `hour` | Hour of day, 0 to 23 |
| `weekday` | 0 = Monday to 6 = Sunday |
| `is_weekend` | 1 if Saturday or Sunday |
| `holiday` | 1 if a public holiday |
| `temperature` | Degrees Celsius |
| `humidity` | Percent |
| `wind_speed` | Metres per second |
| `visibility` | Visibility, in units of 10 m |
| `dew_point` | Dew point temperature, degrees Celsius |
| `solar_radiation` | Sunshine energy, MJ per square metre |
| `rainfall` | Millimetres in that hour |
| `snowfall` | Centimetres in that hour |
| `rentals` | **The value to predict**: bikes rented in that hour |

### Preparing the three files

The original file is one table covering a full year. This guide needs three files, so a small script splits it. The script `prepare_data.py` is included with this guide.

1. Put `SeoulBikeData.csv` and `prepare_data.py` in the same folder.
2. Run `python prepare_data.py SeoulBikeData.csv`.
3. A `data/` folder appears with:

| File | Contents | Roughly | Used for |
|---|---|---|---|
| `train.csv` | December 2017 to April 2018 (winter into spring), leaving out one day in every seven | 3,100 rows | Training and testing the model |
| `live_normal.csv` | The days that were left out of training | 500 rows | Pretending to be normal traffic to the live service |
| `live_shifted.csv` | July and August 2018 (summer and the rainy season) | 1,500 rows | Pretending conditions changed, to trigger drift detection |

The script also removes the hours when the bike system was closed (the original file marks these with `Functioning Day = No`), because zero rentals on those hours has nothing to do with weather or time of day. It converts the date text into a proper `datetime`, adds `weekday` and `is_weekend`, and turns the holiday text into 0 or 1. Row counts may differ by a few rows from the table above.

### Why the files are split this way

The model only ever sees cold months. When you later send it hot, humid, rainy summer data, the inputs look very different from anything it was trained on and its predictions get worse. That is the situation monitoring and retraining are meant to catch, and here it comes from real data instead of an invented shift. You will see the actual size of the drop in the numbers when you get to Part 12. Do not rely on any figure from this guide for it.

---

## 3. What you will have at the end

- A dataset and a model that are both versioned, so any past result can be reproduced.
- A record of every training run, and a registry that says which model version is live.
- A prediction service in a Docker container, running on Kubernetes.
- Automatic tests and image builds on every code change.
- A dashboard showing traffic, speed and errors.
- A report that shows when incoming data stops resembling the training data, and a scheduled job that retrains the model when that happens.

---

## 4. Tools used

| Purpose | Tool |
|---|---|
| Code history | Git and GitHub |
| Dataset and pipeline versioning | DVC |
| File storage (local, S3 compatible) | MinIO |
| Experiment tracking and model registry | MLflow with PostgreSQL |
| Model | LightGBM, pandas |
| Prediction service | FastAPI |
| Tests and code style | pytest, ruff, pre-commit |
| Packaging | Docker and Docker Compose |
| Automation on every change | GitHub Actions, GitHub Container Registry |
| Running the service | Kubernetes (kind, a local cluster) |
| Dashboards | Prometheus and Grafana |
| Drift reports | Evidently |
| Scheduled retraining | Prefect |
| Traffic generator | Locust |

---

## 5. Before you start

Install and check each of these:

```
python --version          (3.10 to 3.12)
git --version
docker --version
docker compose version
kubectl version --client
kind --version
```

You also need a GitHub account. A machine with 8 GB of RAM can run it, but 16 GB is more comfortable because Docker, Kubernetes and Grafana run together. On Windows, use WSL2 with Ubuntu and run everything inside it.

---

## 6. Folder layout

Create this as you go. Each part tells you which files to add.

```
project/
  data/                 CSV files (tracked by DVC, not Git)
  src/
    data/               preprocessing script
    models/             training and evaluation scripts
    api/                prediction service
    monitoring/         drift report, traffic replay
  flows/                scheduled retraining job
  tests/
  k8s/                  Kubernetes files
  monitoring/           Prometheus and Grafana settings
  docker/               Dockerfiles
  .github/workflows/    automation files
  prepare_data.py
  docker-compose.yml
  dvc.yaml
  params.yaml
  requirements.txt
  README.md
```

---

## 7. Step by step

### Part 1: Set up the project

1. Create an empty public repository on GitHub and clone it.
2. Create and activate a Python virtual environment inside the folder.
3. Create `requirements.txt` listing: pandas, numpy, scikit-learn, lightgbm, mlflow, fastapi, uvicorn, pydantic, prometheus-fastapi-instrumentator, evidently, prefect, boto3, pyyaml. Create `requirements-dev.txt` that includes the first file plus pytest, httpx, ruff, pre-commit, dvc[s3], locust. Install the dev file with pip.
4. Add a `.gitignore` that excludes `.venv`, `__pycache__`, `.env`, `mlruns`, and the `data/` folder.
5. Set up pre-commit with the ruff hooks so that style problems are fixed before each commit.
6. Commit and push.

You should see: `git push` works, and pre-commit runs when you commit.

### Part 2: Get the data and train a first model on your own machine

1. Download the dataset (Section 2), run `prepare_data.py`, and copy the resulting `data/` folder into your project.
2. Write `src/data/preprocess.py`. It reads `train.csv`, drops the `datetime` column and any duplicate rows, then splits by time: the first 80% of rows for training and the last 20% for testing. It saves the two parts as separate CSV files.
3. Write `src/models/train.py`. It trains a LightGBM regressor on the training part to predict `rentals`, and prints three numbers for the test part: MAE (average error in bikes), RMSE, and R².
4. Put the model settings (number of trees, learning rate and so on) in a `params.yaml` file that the script reads, instead of typing them into the code.
5. Run both scripts.

You should see: error numbers on the test set. Write them down. They are your baseline.

Do not spend more than an evening here. A better model is not the aim. Note that the test part is the last 20% of the cold months, so it is similar to what the model learned. It will look much better than it will on summer data later.

### Part 3: Version the data with DVC

Git is poor at large files, so DVC keeps the data in storage and Git keeps a small pointer file.

1. Start MinIO, which acts as local cloud storage. Create a `docker-compose.yml` with a single MinIO service (image `minio/minio`, command `server /data --console-address ":9001"`, ports 9000 and 9001, user and password `minioadmin`). Run `docker compose up -d minio`.
2. Open http://localhost:9001, sign in, and create two buckets named `dvc` and `mlflow`.
3. In the project folder run:
   ```
   dvc init
   dvc remote add -d minio s3://dvc
   dvc remote modify minio endpointurl http://localhost:9000
   dvc remote modify --local minio access_key_id minioadmin
   dvc remote modify --local minio secret_access_key minioadmin
   ```
4. Track the training file and upload it:
   ```
   dvc add data/train.csv
   git add data/train.csv.dvc data/.gitignore .dvc/config
   git commit -m "add training data"
   dvc push
   ```
5. Test it: delete `data/train.csv`, then run `dvc pull`. The file returns.
6. Make a second version of the data, for example by appending `live_normal.csv` to `train.csv`, then `dvc add` again and commit. Go back to the earlier commit and run `dvc checkout`. The older file returns.

You should see: you can move between two versions of the dataset using only Git and DVC commands.

### Part 4: Track experiments and keep a model registry with MLflow

1. Add two more services to `docker-compose.yml`: PostgreSQL, and MLflow. MLflow needs a small custom image (the official image plus `psycopg2-binary` and `boto3`). Start MLflow with PostgreSQL as its database and the MinIO `mlflow` bucket as its file store. Give it the MinIO address and the `minioadmin` credentials as environment variables.
2. Run `docker compose up -d --build`, then open http://localhost:5000.
3. Change `train.py` so that each run sends to MLflow: the settings used, the three metrics, the hash of the data file (from the `.dvc` file), and the trained model, registered under the name `bike-demand`. Recording the data hash next to each model is what lets you reproduce a run later.
4. Train five or six times with different settings. In MLflow, select the runs and use Compare to see which settings worked best.
5. In the Models section, open `bike-demand`, pick the best version and give it the alias `production`.
6. Add a step to an `evaluate.py` script that compares a newly trained model against the current `production` one on the same test data, and moves the alias only if the new model is better.

You should see: several versions listed in the registry, with exactly one marked `production`.

### Part 5: Turn the steps into one repeatable pipeline

1. Create `dvc.yaml` with three stages: preprocess, train, evaluate. For each stage, list the script, the files it reads, the files it writes, and the settings it uses from `params.yaml`.
2. Run `dvc repro`. Change one setting in `params.yaml` and run it again.

You should see: only the stages affected by the change run again. `dvc dag` draws the pipeline, and `dvc metrics diff` compares results with an earlier commit.

Commit `dvc.yaml`, `dvc.lock` and `params.yaml`, then run `dvc push`.

### Part 6: Build the prediction service

1. Write `src/api/schemas.py` describing the input: the twelve feature columns (everything in the table in Section 2 except `datetime` and `rentals`). Give each sensible limits so that nonsense is rejected automatically. For example: hour 0 to 23, weekday 0 to 6, humidity 0 to 100, temperature -40 to 50, rainfall and snowfall not negative.
2. Write `src/api/main.py` with three endpoints:
   - `GET /health` returns whether the model has loaded.
   - `POST /predict` takes one set of features and returns the predicted rentals and the model version.
   - `GET /metrics` shows request counts and timings (added by the `prometheus-fastapi-instrumentator` package).
3. On startup, the service loads the model from MLflow using the address `models:/bike-demand@production`. The MLflow address comes from an environment variable.
4. Save every incoming request's features to a file `logs/predictions.jsonl`. This file is used for drift detection in Part 12.
5. Run it with `uvicorn src.api.main:app --port 8000` and open http://localhost:8000/docs to try it in the browser.

You should see: a prediction for a valid request, and an error for an invalid one such as `hour: 99`.

### Part 7: Add tests

1. `tests/test_preprocess.py`: checks that duplicates are removed, there are no empty values, and the 80/20 split is in time order.
2. `tests/test_api.py`: sends a valid request and an invalid one to the service. Replace the real model with a fake one so the tests do not need MLflow running.
3. One test that trains on a small sample and fails if R² falls below a set value. This stops a badly broken model from being released.
4. Add a ruff section to `pyproject.toml` and run `pytest` and `ruff check .`.

You should see: all tests pass on your machine with nothing else running.

### Part 8: Package everything in Docker

1. Write `docker/Dockerfile.api`: start from `python:3.11-slim`, install `requirements.txt`, copy the `src/` folder, run as a normal user (not root), expose port 8000, and start uvicorn. LightGBM needs the `libgomp1` system package, so install that too.
2. Add a `.dockerignore` listing `.venv`, `data`, `mlruns`, `.git`.
3. Add an `api` service to `docker-compose.yml`. It uses the MLflow address `http://mlflow:5000` (inside Docker, services reach each other by name, not `localhost`), plus the MinIO address and credentials.
4. Run `docker compose up -d --build`, then `curl localhost:8000/health`.

You should see: the whole system (MinIO, PostgreSQL, MLflow, the API) starting with one command.

### Part 9: Automate tests and builds with GitHub Actions

1. Create `.github/workflows/ci.yml`. It runs on every pull request and push to `main`: check out the code, set up Python 3.11, install the dev requirements, run `ruff check`, run `pytest`.
2. Create `.github/workflows/cd.yml`. It runs on push to `main`: log in to `ghcr.io` with the built-in `GITHUB_TOKEN`, build the API image, and push it with two tags, `latest` and the commit hash. Image names must be all lowercase.
3. In the GitHub repository settings, protect the `main` branch: require a pull request and a passing CI check before merging.
4. From now on, work on a branch and open a pull request for each change.
5. Add the CI status badge to the top of this README.

You should see: a pull request with a failing test cannot be merged, and each merge to `main` adds a new image to the Packages section of your repository, tagged with its commit hash.

Note: GitHub's servers cannot reach a Kubernetes cluster running on your laptop, so the deployment step in Part 10 is done by hand with `kubectl`. If you want it automatic, install a self-hosted GitHub runner on your machine.

### Part 10: Run it on Kubernetes

1. Create a local cluster: `kind create cluster --name demo`.
2. MLflow still runs in Docker Compose on your machine. Pods reach it through the host address (`host.docker.internal` on Docker Desktop). Store that address in a ConfigMap.
3. Write `k8s/deployment.yaml`: 2 replicas of your GHCR image, port 8000, a readiness check and a liveness check both on `/health`, and CPU and memory requests and limits.
4. Write `k8s/service.yaml` exposing the deployment inside the cluster on port 80.
5. Deploy and test:
   ```
   kubectl apply -f k8s/
   kubectl get pods -w
   kubectl port-forward svc/<service-name> 8080:80
   curl localhost:8080/health
   ```
6. Try these, since they show what Kubernetes is for:
   - Delete a pod and watch a new one start.
   - Scale to 4 replicas with `kubectl scale`.
   - Change the image tag to a newer one and apply. Watch the rolling update with `kubectl rollout status`.
   - Undo it with `kubectl rollout undo`.

If a pod shows `ImagePullBackOff`, the image name or tag is wrong, or the GHCR package is private. Make the package public in its settings.

You should see: an update and a rollback with no failed requests while Locust sends traffic in the background.

### Part 11: Dashboards with Prometheus and Grafana

1. Add Prometheus and Grafana to `docker-compose.yml`. Give Prometheus a small `monitoring/prometheus.yml` that scrapes your API's `/metrics` every 5 seconds.
2. Open Grafana at http://localhost:3000 (user and password `admin`). Add Prometheus as a data source with the address `http://prometheus:9090`.
3. Create a dashboard with these panels:
   - Requests per second: `sum(rate(http_requests_total[1m]))`
   - Errors per second: `sum(rate(http_requests_total{status="5xx"}[1m]))`
   - 95th percentile response time: `histogram_quantile(0.95, sum(rate(http_request_duration_seconds_bucket[1m])) by (le))`
4. Write a Locust file that sends rows from `live_normal.csv` to `/predict`, run it, and watch the panels move.
5. Export the dashboard as JSON into `monitoring/grafana/` and commit it.

You should see: traffic and response time on the dashboard changing as you raise and lower the Locust user count.

### Part 12: Detect drift with Evidently

Drift means the data arriving at the live service no longer looks like the data the model was trained on.

1. Write `src/monitoring/simulate_traffic.py`. It reads a CSV, drops `datetime` and `rentals`, and sends each remaining row to the API's `/predict`. Keep the real `rentals` values aside, because you will compare them to the predictions in step 5.
2. Replay `live_normal.csv`. Then clear `logs/predictions.jsonl` and replay `live_shifted.csv`.
3. Write `src/monitoring/drift.py`. It compares the training features with the logged requests using Evidently's data drift report, saves `reports/drift.html`, and prints whether drift was found and what share of columns drifted.
4. Open both reports side by side.
5. Measure the damage: compute MAE for the predictions on `live_normal.csv` and on `live_shifted.csv` against the real `rentals`.

You should see: little or no drift for `live_normal.csv`, and drift reported for `live_shifted.csv`, with temperature and dew point among the columns that stand out. The MAE for the summer data should be clearly worse. Write both numbers down.

Evidently's interface changes between versions. If imports fail, pin the version you installed and follow the documentation for that version.

Write three or four lines in your own words about the difference between data drift (inputs change), concept drift (the relationship between inputs and rentals changes) and delayed labels (you only learn the real rentals later). Interviewers ask about this.

### Part 13: Retrain automatically with Prefect

1. Write `flows/retrain_flow.py` with one flow: run the drift check; if drift is found, run `dvc repro` (which trains, evaluates and promotes the model if it is better); otherwise do nothing.
2. Schedule it to run daily at 2 a.m.
3. Start `prefect server start` in one terminal and the flow in another. Watch runs at http://localhost:4200.
4. Run the full demonstration:
   1. Replay `live_shifted.csv` and confirm drift is reported.
   2. Treat July as labelled data that has now arrived. Append the July rows of `live_shifted.csv` to the training data, run `dvc add`, commit, and let the flow retrain.
   3. Confirm a new model version appears in MLflow and that the `production` alias moves only if it is better.
   4. Restart the API pods with `kubectl rollout restart` so they load the new model.
   5. Replay the August rows and compare MAE with what the old model gave on the same rows.

You should see: lower error on August with the retrained model than with the original one. If it is not lower, check that the retraining data really contains July and that the comparison uses the same August rows.

---

## 8. Final checklist

- Code is in Git and data is versioned in DVC.
- `dvc repro` rebuilds the model from a fresh clone.
- MLflow has at least five runs and one `production` model.
- The API validates input and has `/health`, `/metrics` and request logging.
- Tests and style checks pass locally and in GitHub Actions.
- Each merge to `main` publishes an image tagged with the commit hash.
- The `main` branch cannot be changed without a passing pull request.
- The API runs on Kubernetes with 2 or more replicas; you have done an update and a rollback.
- The Grafana dashboard is saved in the repository.
- The drift report separates `live_normal.csv` from `live_shifted.csv`.
- The Prefect flow retrains when drift is found, and August error improves.
- No passwords or keys are committed. Search with `git log -p | grep -i secret`.
- The README has an architecture diagram, screenshots and a short demo recording.

---

## 9. Common problems

| Problem | Likely cause |
|---|---|
| `prepare_data.py` fails on reading the file | Make sure you pass the path to `SeoulBikeData.csv`. The script reads it as Latin-1 because of the degree symbols in the headers |
| `dvc push` says connection refused | MinIO is not running, or the endpoint address is wrong |
| MLflow cannot save a model (`NoCredentialsError`) | The MinIO credentials or `MLFLOW_S3_ENDPOINT_URL` are missing where you run the training |
| `NoSuchBucket` | Create the `dvc` and `mlflow` buckets in the MinIO console |
| API fails to start inside Docker | No model has the `production` alias yet, or the MLflow address uses `localhost` instead of `mlflow` |
| `libgomp.so.1` error | Install `libgomp1` in the Dockerfile |
| Pod in `ImagePullBackOff` | Wrong image name or tag, or a private package |
| Pod in `CrashLoopBackOff` | Run `kubectl logs <pod>`. Usually the pod cannot reach MLflow |
| CI fails but tests pass locally | Unpinned package versions, or a file that is only on your machine |
| Grafana says "No data" | Prometheus cannot reach the API. Check http://localhost:9090/targets |

---

## 10. Optional extras

- Try the other half of the year: train on all months up to August and check how autumn behaves.
- Use the Washington DC Capital Bikeshare dataset (https://archive.ics.uci.edu/dataset/275/bike+sharing+datase) as a second city and compare.
- Move MLflow into the cluster with Helm.
- Deploy to a free cloud tier.
- Add data checks with Great Expectations or Pandera before training.
- Send 10% of traffic to a new model before switching fully (canary release).
- Scan images with Trivy and enable Dependabot.
- Let ArgoCD keep the cluster in sync with the Git repository.

---

## 11. Explaining the project

A short description you can use: "A bike rental demand model on real Seoul data, with versioned data, tracked and registered models, tested and containerised releases to Kubernetes, live monitoring, and drift-triggered retraining."

Questions to prepare for:
- How do you reproduce a model? Git commit, DVC data version, `params.yaml`, and the data hash logged in MLflow.
- How do you roll back a bad model? Move the `production` alias back to the earlier version and restart the pods. For bad code, use `kubectl rollout undo`.
- How do you know a model got worse? Drift reports and prediction statistics now; comparison against true values once they arrive.
- Why tag images with the commit hash? It shows exactly which code is running and makes rollback exact. `latest` does not.
- What would change at larger scale? Managed storage and registry, a feature store, GitOps, canary releases, autoscaling and proper secret management.

Suggested pace: Parts 1 to 5 in the first weekend, Parts 6 to 9 in the second, Parts 10 to 13 in the third. Commit after each part.
