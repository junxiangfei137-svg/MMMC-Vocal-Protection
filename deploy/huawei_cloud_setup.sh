#!/usr/bin/env bash
# One-Click Environment Setup & Training Pipeline for Huawei Cloud Ubuntu 20.04/22.04 (GPU/CPU ECS)
set -e

echo "=== [1/4] Configuring Huawei Cloud PyPI & HuggingFace Mirrors ==="
export HF_ENDPOINT="https://hf-mirror.com"
pip config set global.index-url https://repo.huaweicloud.com/repository/pypi/simple

sudo apt-get update && sudo apt-get install -y ffmpeg libsndfile1 build-essential

echo "=== [2/4] Installing Python Dependencies ==="
pip install --upgrade pip
pip install -r requirements.txt

echo "=== [3/4] Preparing MUSDB18 Preview Stems & Demo Dataset ==="
python3 scripts/prepare_data.py --demo --num-tracks 18 --out-dir data/musdb18_demo
python3 scripts/prepare_data.py --download-musdb-preview --out-dir data/musdb18_hq || true

echo "=== [4/4] Environment Ready! ==="
echo "To train Standard MMMC: python3 scripts/train.py --data-dir data/musdb18_hq --mode standard --epochs 20 --amp"
echo "To train Robust-MMMC:   python3 scripts/train.py --data-dir data/musdb18_hq --mode robust --epochs 20 --amp"
echo "To start Web Server:    nohup uvicorn app.server:app --host 0.0.0.0 --port 8000 > server.log 2>&1 &"
