# Dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# copy training code
COPY train.py /app/train.py

# default command (override with docker run or compose)
CMD ["python", "train.py", "--data-dir", "/data", "--log-dir", "/logs", "--ckpt-dir", "/checkpoints"]
