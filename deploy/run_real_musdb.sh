#!/usr/bin/env bash
set -e

cd /root/mmmc

echo "=== [1/5] Extracting Real Human MUSDB18 Multi-Track Songs ==="
rm -rf data/musdb18_hq
python3 scripts/prepare_data.py --from-zip /root/MUSDB18-7-STEMS.zip --out-dir data/musdb18_hq

echo "=== [2/5] Training Standard MMMC on Real MUSDB18 Human Vocals ==="
python3 scripts/train.py --data-dir data/musdb18_hq --mode standard --epochs 15 --max-tracks 40 --offline-losses

echo "=== [3/5] Training Robust-MMMC (+15 Bonus EOT) on Real MUSDB18 Human Vocals ==="
python3 scripts/train.py --data-dir data/musdb18_hq --mode robust --epochs 15 --max-tracks 40 --offline-losses

echo "=== [4/5] Running Table 2 Ablation + Table 1 + Real Singer Figure 2 + Bonus 5-Channel Benchmark ==="
python3 scripts/run_ablation.py --data-dir data/musdb18_hq --epochs 6 --max-tracks 25 --offline-losses
python3 scripts/evaluate_all.py --data-dir data/musdb18_hq --offline-losses

echo "=== [5/5] Restarting Permanent Huawei Cloud Web Service with Real MUSDB18 Presets ==="
systemctl restart mmmc.service
sleep 3
curl -fsS http://127.0.0.1:8000/api/health
echo ""
echo "=== ALL REAL MUSDB18 EXPERIMENTS & WEB STUDIO UPDATED! ==="
