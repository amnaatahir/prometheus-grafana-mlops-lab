import os
import time
import requests
from prometheus_client import start_http_server, Counter, Gauge

RECORDS_URL = os.environ.get("RECORDS_URL", os.environ.get("DATA_LAKE_URL", "http://localhost:6500/records"))
POLL_INTERVAL = int(os.environ.get("POLL_INTERVAL", "10"))

# Metrics
records_total = Counter("records_processed_total", "Total records processed from records endpoint")
records_last_ts = Gauge("records_last_sample_timestamp_seconds", "Last sample timestamp (epoch seconds)")
model_accuracy = Gauge("model_accuracy", "Estimated model accuracy (0-1)")
records_count = Gauge("records_count_last_poll", "Number of records in last poll")
records_fetch_error = Counter("records_fetch_errors_total", "Total errors fetching records endpoint")

def fetch_and_update():
    try:
        r = requests.get(RECORDS_URL, timeout=8)
        r.raise_for_status()
        data = r.json()
        n = len(data) if isinstance(data, list) else 1
        records_total.inc(n)
        records_count.set(n)
        records_last_ts.set(time.time())

        # Simple placeholder "accuracy" = fraction of label==1 in the polled batch
        try:
            if isinstance(data, list):
                labels = [int(item.get("label", 0)) for item in data if isinstance(item, dict)]
            else:
                labels = [int(data.get("label", 0))]
            if labels:
                frac = sum(labels) / len(labels)
                model_accuracy.set(frac)
        except Exception:
            # ignore label parsing errors
            pass

    except Exception as e:
        records_fetch_error.inc(1)
        print("Fetch error:", e)

if __name__ == "__main__":
    start_http_server(9000)
    print(f"Records exporter started. Polling {RECORDS_URL} every {POLL_INTERVAL}s and exposing metrics on :9000/metrics")
    while True:
        fetch_and_update()
        time.sleep(POLL_INTERVAL)
