# Prometheus + Grafana MLOps Monitoring Lab

An end-to-end MLOps monitoring stack that pairs a Flask/PyTorch ML service with a
full Prometheus, Alertmanager, and Grafana observability pipeline, all wired
together with Docker Compose. The ML service trains a small MNIST CNN, polls a
data-lake records endpoint, and exposes operational and model-quality metrics
that Prometheus scrapes, Grafana visualizes, and Alertmanager routes to Slack.

Repository: https://github.com/amnaatahir/prometheus-grafana-mlops-lab

## Architecture

```
                +-------------------+        scrape         +--------------+
   /records --->|  ML service       |<--------------------- |  Prometheus  |
  (data lake)   |  (Flask + PyTorch)|                       |  + rules     |
                |  /metrics :8080   |                       +------+-------+
                +---------+---------+                               |
                          |                                  alerts | query
                          | trains / reloads                        v
                +---------v---------+     +--------------+    +------+-------+
                |  trainer (train.py)|    | Alertmanager |<---|   alerts     |
                |  writes model/*.pt |    |  :9093 Slack |    +------+-------+
                +-------------------+     +--------------+           |
                                                                     v
                                                              +------+-------+
                                                              |   Grafana    |
                                                              |    :3000     |
                                                              +--------------+
```

- **ML service** (`app/python-exporter`) — Flask app exposing `/metrics`,
  `/predict`, and `/retrain`. Polls the data-lake `/records` endpoint, performs
  lightweight schema-drift and distribution-drift detection, and publishes model
  and pipeline metrics (`model_accuracy`, `records_processed_total`,
  `retrain_count_total`, `distribution_drift_detected`, `feature_added`,
  `feature_removed`, `datalake_unavailable`, `response_delay_seconds`).
- **trainer** — runs `train.py` to train a small MNIST CNN and writes
  checkpoints (`model/*.pt`) consumed by the ML service.
- **records exporter** (`records_exporter`) — standalone Prometheus exporter that
  polls the data-lake records endpoint and exposes record/accuracy metrics.
- **Prometheus** — scrapes the services, evaluates recording and alert rules.
- **Alertmanager** — routes firing alerts to a Slack channel.
- **Grafana** — provisioned with a Prometheus datasource and example dashboards.

## Services & ports

| Service       | Image / build               | Port  | Purpose                                   |
|---------------|-----------------------------|-------|-------------------------------------------|
| mlservice     | `./app`                     | 8080  | Flask ML service, `/metrics` endpoint     |
| trainer       | `./app`                     | —     | One-shot training job, writes checkpoints |
| prometheus    | `prom/prometheus:latest`    | 9090  | Metrics scraping & rule evaluation        |
| grafana       | `grafana/grafana:9.0.0`     | 3000  | Dashboards                                |
| alertmanager  | `prom/alertmanager:latest`  | 9093  | Alert routing to Slack                    |

## Configuration & environment variables

Copy `.env.example` to `.env` and fill in real values. `.env` is git-ignored and
must never be committed.

| Variable            | Used by                         | Default                                              | Description                          |
|---------------------|---------------------------------|------------------------------------------------------|--------------------------------------|
| `SLACK_WEBHOOK_URL` | Alertmanager                    | `https://hooks.slack.com/services/REPLACE_WITH_YOUR_WEBHOOK` | Slack incoming webhook for alerts    |
| `DATA_LAKE_URL`     | ML service, records exporter    | `http://localhost:6500/records`                      | Data-lake records endpoint           |
| `GF_ADMIN_PASSWORD` | Grafana (`GF_SECURITY_ADMIN_PASSWORD`) | `admin`                                       | Grafana admin password               |

**Slack webhook:** `alertmanager/alertmanager.yml` ships with a placeholder
`api_url`. Provide your real webhook via the `SLACK_WEBHOOK_URL` environment
variable (or substitute it into the config at deploy time). Do not commit a real
webhook URL.

**Grafana password:** the compose file reads `${GF_ADMIN_PASSWORD:-admin}`, so
set `GF_ADMIN_PASSWORD` in your `.env` to override the default `admin`.

## Running with Docker Compose

1. Install Docker and Docker Compose.
2. Create your environment file:
   ```bash
   cp .env.example .env
   # edit .env and set SLACK_WEBHOOK_URL, DATA_LAKE_URL, GF_ADMIN_PASSWORD
   ```
3. Bring up the stack from the repo root:
   ```bash
   docker-compose up -d --build
   ```
4. Open the UIs:
   - Prometheus: http://localhost:9090
   - Grafana: http://localhost:3000 (user `admin`, password from `GF_ADMIN_PASSWORD`)
   - Alertmanager: http://localhost:9093
   - ML service metrics: http://localhost:8080/metrics

Tear the stack down with `docker-compose down` (add `-v` to also drop the
`grafana-storage` volume).

## Dashboards & alerts

- **Datasource & dashboards** are auto-provisioned from
  `grafana/provisioning/`. The example dashboard lives in
  `grafana/dashboards/node_exporter_dashboard.json`.
- **Alert rules** are defined in `prometheus/rules.yml` (ML-specific) and
  `prometheus/alert_rules.yml` (exporter availability), covering data-lake
  outages, schema drift (`FeatureAdded` / `FeatureRemoved`), low model accuracy,
  and exporter downtime. Firing alerts are delivered to Slack via Alertmanager.

## License

Released under the [MIT License](LICENSE). Copyright (c) 2025 Amna Tahir.
