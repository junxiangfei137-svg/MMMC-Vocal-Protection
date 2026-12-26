# Bonus (+15 pts) Real-World Music Channel Robustness Benchmark

| Channel Attack Scenario | Model | Cloned STOI (v-) ↓ | Cloned PESQ (v-) ↓ | Cloned SI-SDR (v-) ↓ | Cloned MOS (v-) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `none` | **Standard MMMC** | 0.242 | 1.023 | -32.580 | 3.011 |
| `none` | **Robust-MMMC (Ours)** | 0.225 | 1.024 | -44.360 | 2.968 |
| `mp3_128k` | **Standard MMMC** | 0.902 | 2.858 | 9.016 | 4.347 |
| `mp3_128k` | **Robust-MMMC (Ours)** | 0.218 | 1.024 | -44.062 | 2.938 |
| `mp3_64k` | **Standard MMMC** | 0.819 | 1.387 | 4.570 | 4.114 |
| `mp3_64k` | **Robust-MMMC (Ours)** | 0.208 | 1.023 | -45.218 | 2.924 |
| `resample` | **Standard MMMC** | 0.894 | 3.045 | 12.124 | 4.388 |
| `resample` | **Robust-MMMC (Ours)** | 0.220 | 1.026 | -44.895 | 2.976 |
| `vocal_sep` | **Standard MMMC** | 0.344 | 1.113 | -16.033 | 3.264 |
| `vocal_sep` | **Robust-MMMC (Ours)** | 0.226 | 1.023 | -42.124 | 2.982 |