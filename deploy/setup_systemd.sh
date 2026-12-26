#!/usr/bin/env bash
set -e

cd /root/mmmc

echo "=== [1/3] Re-running Standard vs Robust for Crisp MP3 Failure Contrast (~40s) ==="
python3 scripts/train.py --data-dir data/musdb18_demo --mode standard --epochs 12 --offline-losses
python3 scripts/train.py --data-dir data/musdb18_demo --mode robust --epochs 12 --offline-losses
python3 scripts/evaluate_all.py --data-dir data/musdb18_demo --offline-losses

echo "=== [2/3] Registering Permanent systemd Service (Survives SSH exit & Auto-Starts on Boot!) ==="
fuser -k 8000/tcp >/dev/null 2>&1 || true

cat >/etc/systemd/system/mmmc.service <<'EOF'
[Unit]
Description=MMMC Vocal Cloning Defense Web Studio
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory=/root/mmmc
ExecStart=/usr/bin/python3 -m uvicorn app.server:app --host 0.0.0.0 --port 8000
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable mmmc.service
systemctl restart mmmc.service

echo "=== [3/3] Verifying Service Status on Port 8000 ==="
for i in $(seq 1 15); do
    sleep 1
    if curl -fsS http://127.0.0.1:8000/api/health; then
        echo ""
        echo "=== SUCCESS! mmmc.service is ACTIVE and auto-starts on boot! ==="
        echo "=== Refresh http://113.44.250.42:8000 in your browser right now! ==="
        exit 0
    fi
done

systemctl status mmmc.service --no-pager || true
exit 1
