"""Dataset Preparation & Demo Stem Generator Script.

Supports:
1. `--from-zip /path/to/MUSDB18-7-STEMS.zip`: Offline extraction of real MUSDB18 150-song stems!
2. `--download-musdb-preview`: Online Zenodo download of MUSDB18 7s preview stems.
3. `--demo`: Synthetic multi-genre stems fallback.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mmmc.data.musdb_dataset import save_audio_mono, synthesize_demo_song_stems


def build_demo_dataset(out_dir: Path, num_tracks: int = 12, sr: int = 16000) -> None:
    styles = ["pop", "rock", "ballad"]
    for i in range(num_tracks):
        style = styles[i % len(styles)]
        track_dir = out_dir / f"track_{i + 1:03d}_{style}"
        stems = synthesize_demo_song_stems(duration_sec=4.096, sr=sr, style=style, seed=100 + i)
        save_audio_mono(track_dir / "vocals.wav", stems["vocal"], sr=sr)
        save_audio_mono(track_dir / "accompaniment.wav", stems["accompaniment"], sr=sr)
    print(f"[OK] Generated {num_tracks} multi-style MUSDB-compatible stem tracks in: {out_dir}")


def extract_real_musdb(out_dir: Path, zip_path: str = "") -> None:
    raw_dir = out_dir / "raw_musdb"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if zip_path and Path(zip_path).exists():
        print(f"[Unzip] Extracting real MUSDB18 archive {zip_path} -> {raw_dir} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)

    stem_files = sorted(raw_dir.rglob("*.stem.mp4"))
    extracted = 0

    # Strategy A: Direct stempeg decoding of every `.stem.mp4` (works regardless of nested folder layout!)
    if stem_files:
        try:
            import stempeg  # type: ignore

            for idx, sf in enumerate(stem_files):
                # Native Instruments Stem MP4 layout: 0=mixture, 1=drums, 2=bass, 3=other, 4=vocals
                stems_audio, sr = stempeg.read_stems(str(sf))
                sr = int(sr)
                if stems_audio.shape[0] >= 5:
                    vocal_mono = stems_audio[4].mean(axis=-1).astype(np.float32)
                    acc_mono = (stems_audio[1] + stems_audio[2] + stems_audio[3]).mean(axis=-1).astype(np.float32)
                else:
                    vocal_mono = stems_audio[-1].mean(axis=-1).astype(np.float32)
                    acc_mono = (stems_audio[0] - stems_audio[-1]).mean(axis=-1).astype(np.float32)

                clean_stem_name = sf.name.replace(".stem.mp4", "")
                safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in clean_stem_name)
                t_dir = out_dir / f"{idx + 1:03d}_{safe_name}"
                # Resample right at extraction to 16 kHz mono so training/Web UI loads instantaneously!
                from scipy import signal
                import math

                if sr != 16000:
                    g = math.gcd(sr, 16000)
                    vocal_mono = signal.resample_poly(vocal_mono, 16000 // g, sr // g).astype(np.float32)
                    acc_mono = signal.resample_poly(acc_mono, 16000 // g, sr // g).astype(np.float32)
                save_audio_mono(t_dir / "vocals.wav", vocal_mono, sr=16000)
                save_audio_mono(t_dir / "accompaniment.wav", acc_mono, sr=16000)
                extracted += 1

            print(f"[OK] Successfully decoded {extracted} REAL human MUSDB18 songs (16kHz stems) into {out_dir}!")
            return
        except Exception as exc:
            print(f"[Warn] Direct stempeg pass encountered {exc}, trying musdb.DB loader...")

    # Strategy B: Official musdb.DB loader
    import musdb  # type: ignore

    musdb_root = raw_dir
    for sf in stem_files:
        if sf.parent.name in ("train", "test"):
            musdb_root = sf.parent.parent
            break

    db = musdb.DB(root=str(musdb_root), download=not bool(stem_files))
    for idx, track in enumerate(db.tracks):
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in track.name)
        t_dir = out_dir / f"{idx + 1:03d}_{safe_name}"
        sr = int(track.rate)
        vocal_mono = track.targets["vocals"].audio.mean(axis=1)
        acc_mono = track.targets["accompaniment"].audio.mean(axis=1)
        save_audio_mono(t_dir / "vocals.wav", vocal_mono, sr=sr)
        save_audio_mono(t_dir / "accompaniment.wav", acc_mono, sr=sr)
        extracted += 1
    print(f"[OK] Extracted {extracted} official MUSDB18 tracks into {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MUSDB18 stems or synthetic demo stems.")
    parser.add_argument("--demo", action="store_true", help="Create multi-style demo stems.")
    parser.add_argument("--num-tracks", type=int, default=12)
    parser.add_argument("--download-musdb-preview", action="store_true")
    parser.add_argument("--from-zip", type=str, default="", help="Path to MUSDB18-7-STEMS.zip")
    parser.add_argument("--out-dir", type=str, default="data/musdb18_demo")
    args = parser.parse_args()

    out_dir = ROOT / args.out_dir
    if args.from_zip or args.download_musdb_preview:
        extract_real_musdb(out_dir, zip_path=args.from_zip)
    else:
        build_demo_dataset(out_dir, num_tracks=args.num_tracks)


if __name__ == "__main__":
    main()
