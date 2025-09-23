#!/bin/bash
# userdata for Ubuntu 22.04 AMI (run as root)
apt-get update
apt-get install -y docker.io git
curl -L "https://github.com/docker/compose/releases/latest/download/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
chmod +x /usr/local/bin/docker-compose
usermod -aG docker ubuntu
# clone your repo (replace URL)
cd /home/ubuntu
git clone https://github.com/<yourusername>/prometheus-grafana-lab-amntahir.git
cd prometheus-grafana-lab-amntahir
/usr/local/bin/docker-compose up -d --build
