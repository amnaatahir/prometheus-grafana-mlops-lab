# app/app.py
import os, time, threading, subprocess, json
from flask import Flask, request, jsonify, Response
from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST
import requests
import torch
import numpy as np

app = Flask(__name__)

# Metrics (names required by spec)
model_accuracy = Gauge('model_accuracy', 'Model validation accuracy')
records_processed_total = Counter('records_processed_total', 'Total records processed')
retrain_count_total = Counter('retrain_count_total', 'Total retrain count')
distribution_drift_detected = Counter('distribution_drift_detected', 'Distribution drift events')
feature_added = Counter('feature_added', 'Feature added count')
feature_removed = Counter('feature_removed', 'Feature removed count')
datalake_unavailable = Counter('datalake_unavailable', 'Data lake 503 events')
response_delay_seconds = Histogram('response_delay_seconds', 'Response latency seconds')

MODEL_PATH = "./model"
CURRENT_MODEL_FILE = None
MODEL = None

# basic expected features set (empty until first batch)
expected_features = set()
baseline_stats = {}

def load_latest_model():
    global MODEL, CURRENT_MODEL_FILE
    if not os.path.exists(MODEL_PATH):
        os.makedirs(MODEL_PATH, exist_ok=True)
    files = sorted([f for f in os.listdir(MODEL_PATH) if f.endswith('.pt')])
    if not files:
        print("No model file found.")
        MODEL = None
        CURRENT_MODEL_FILE = None
        return
    latest = files[-1]
    if latest == CURRENT_MODEL_FILE:
        return
    path = os.path.join(MODEL_PATH, latest)
    print("Loading model", path)
    try:
        ckpt = torch.load(path, map_location='cpu')
        # for simplicity we don't recreate model architecture, but in real code you must
        # here just store accuracy metric
        acc = ckpt.get('accuracy')
        if acc is not None:
            model_accuracy.set(float(acc))
        CURRENT_MODEL_FILE = latest
    except Exception as e:
        print("Failed to load model:", e)

@app.route('/metrics')
def metrics():
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)

@app.route('/predict', methods=['POST'])
def predict():
    start = time.time()
    payload = request.json
    records = payload.get('records', [])
    # dummy predictions — replace with real model inference
    preds = [0 for _ in records]
    records_processed_total.inc(len(records))
    latency = time.time() - start
    response_delay_seconds.observe(latency)
    return jsonify({'predictions': preds})

@app.route('/retrain', methods=['POST'])
def retrain_endpoint():
    # trigger training script in background (trainer will write to model/ volume)
    threading.Thread(target=run_training).start()
    return jsonify({'status': 'retrain started'})

def run_training():
    # increment retrain metric and run training
    retrain_count_total.inc()
    print("Starting retraining via trainer script...")
    # run train.py from same folder
    p = subprocess.Popen(['python', 'train.py', '--epochs', '1', '--ckpt-dir', './model'], cwd=os.getcwd())
    p.wait()
    print("Retraining finished, reloading model.")
    load_latest_model()

def poll_datalake():
    url = os.environ.get("DATA_LAKE_URL", "http://localhost:6500/records")
    while True:
        try:
            t0 = time.time()
            r = requests.get(url, timeout=5)
            latency = time.time() - t0
            response_delay_seconds.observe(latency)
            if r.status_code == 503:
                datalake_unavailable.inc()
            elif r.status_code == 200:
                data = r.json()
                # expect { "records": [ { ... }, ... ] }
                if isinstance(data, dict) and 'records' in data:
                    recs = data['records']
                    if recs:
                        # schema detection
                        rec_keys = set(recs[0].keys())
                        global expected_features
                        added = rec_keys - expected_features
                        removed = expected_features - rec_keys
                        if added:
                            feature_added.inc(len(added))
                            expected_features |= added
                        if removed:
                            feature_removed.inc(len(removed))
                            expected_features -= removed
                        # TODO: simple drift detection placeholder (mean comparison)
                        # update baseline_stats on first batch
                        for k, v in recs[0].items():
                            try:
                                x = float(v)
                                if k not in baseline_stats:
                                    baseline_stats[k] = x
                                else:
                                    prev = baseline_stats[k]
                                    if abs(x - prev) / (abs(prev) + 1e-6) > 0.5:
                                        distribution_drift_detected.inc()
                                        baseline_stats[k] = x
                            except:
                                pass
                        # optionally call predict automatically:
                        # requests.post('http://localhost:8080/predict', json={'records': recs})
            else:
                print("Datalake returned", r.status_code)
        except requests.exceptions.RequestException as e:
            print("Datalake request failed:", e)
            datalake_unavailable.inc()
        # reload model if new file written
        load_latest_model()
        time.sleep(5)

if __name__ == '__main__':
    # start polling thread
    threading.Thread(target=poll_datalake, daemon=True).start()
    # load any model that exists
    load_latest_model()
    # run server
    app.run(host='0.0.0.0', port=8080)
