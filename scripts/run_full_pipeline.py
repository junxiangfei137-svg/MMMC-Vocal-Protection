"""One-Click Full Reproduction & Bonus Experiment Pipeline (For Tonight's Cloud/Local Sprint).

Executes the entire experimental deliverables chain in one command:
1. Prepares dataset (`MUSDB18` official 7s real vocal tracks if `musdb` is available, else multi-style stems).
2. Trains `mmmc_standard.pt` (Paper baseline) & `mmmc_robust.pt` (+15 Bonus EOT + Feature Loss),
   recording GPU VRAM & epoch runtime to `checkpoints/resource_profile_*.json`.
3. Runs Paper Table 2 (5-row Loss Contributions Ablation) -> `outputs/table2_ablation.md`.
4. Runs Paper Table 1 (Vocals & Reconstructed Full Songs), Paper Figure 2 (`outputs/fig2_quadruplet_sample.png`),
   and +15 Bonus 5-Channel Robustness Table & PSD Plot (`outputs/bonus_channel_robustness.md`, `outputs/bonus_psd_mechanism.png`).

Usage:
    # Standard Huawei Cloud GPU run (~15-25 mins total on T4 GPU):
    python scripts/run_full_pipeline.py --epochs 20 --ablation-epochs 8 --amp

    # Fast local CPU emergency run (~3-5 mins total on laptop CPU if needed as backup!):
    python scripts/run_full_pipeline.py --fast-cpu
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_step(title: str, cmd: list[str]) -> None:
    print("\n" + "=" * 68, flush=True)
    print(f"  {title}", flush=True)
    print(f"  CMD: {' '.join(cmd)}", flush=True)
    print("=" * 68, flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all MMMC training, ablation, and bonus evaluations.")
    parser.add_argument("--epochs", type=int, default=20, help="Main training epochs.")
    parser.add_argument("--ablation-epochs", type=int, default=8, help="Table 2 ablation epochs per row.")
    parser.add_argument("--amp", action="store_true", help="Enable mixed precision on GPU.")
    parser.add_argument("--fast-cpu", action="store_true", help="Fast 3-minute CPU mode for local backup.")
    args = parser.parse_args()

    py = sys.executable
    data_dir = "data/musdb18_hq"

    if args.fast_cpu:
        data_dir = "data/musdb18_demo"
        epochs = 4
        ab_epochs = 3
        extra_flags = ["--offline-losses", "--max-tracks", "6", "--batch-size", "4"]
        run_step(
            "[1/5] Generating local multi-style vocal+accompaniment dataset",
            [py, "scripts/prepare_data.py", "--demo", "--num-tracks", "8", "--out-dir", data_dir],
        )
    else:
        epochs = args.epochs
        ab_epochs = args.ablation_epochs
        extra_flags = ["--amp"] if args.amp else []
        # Try official MUSDB18 preview download first; ensure demo fallback tracks also exist if download fails
        try:
            import musdb  # type: ignore  # noqa: F401

            run_step(
                "[1/5] Downloading & extracting official MUSDB18 real song stems",
                [py, "scripts/prepare_data.py", "--download-musdb-preview", "--out-dir", data_dir],
            )
        except Exception:
            data_dir = "data/musdb18_demo"

        if not (ROOT / data_dir).exists() or not any((ROOT / data_dir).rglob("*.wav")):
            data_dir = "data/musdb18_demo"
            run_step(
                "[1/5] Preparing multi-style stem dataset",
                [py, "scripts/prepare_data.py", "--demo", "--num-tracks", "18", "--out-dir", data_dir],
            )

    run_step(
        "[2/5] Training Standard MMMC (Paper Reproduction Baseline)",
        [py, "scripts/train.py", "--data-dir", data_dir, "--mode", "standard", "--epochs", str(epochs), *extra_flags],
    )

    run_step(
        "[3/5] Training Robust-MMMC (+15 Bonus EOT Channel + Feature Loss)",
        [py, "scripts/train.py", "--data-dir", data_dir, "--mode", "robust", "--epochs", str(epochs), *extra_flags],
    )

    ab_flags = ["--offline-losses"] if args.fast_cpu else []
    run_step(
        "[4/5] Running Paper Table 2 (5-Row Loss Ablation Study)",
        [py, "scripts/run_ablation.py", "--data-dir", data_dir, "--epochs", str(ab_epochs), *ab_flags],
    )

    run_step(
        "[5/5] Generating Paper Table 1, Figure 2 Spectrograms & +15 Bonus Robustness Report",
        [py, "scripts/evaluate_all.py", "--data-dir", data_dir, *ab_flags],
    )

    print("\n" + "#" * 68, flush=True)
    print("  ALL EXPERIMENTS COMPLETED SUCCESSFULLY!", flush=True)
    print("  1. Weights & GPU Profile -> checkpoints/mmmc_standard.pt, mmmc_robust.pt, resource_profile_*.json", flush=True)
    print("  2. Tables & Figures      -> outputs/table1_evaluation.md, table2_ablation.md, bonus_channel_robustness.md", flush=True)
    print("  3. Visual Plots          -> outputs/fig2_quadruplet_sample.png, outputs/bonus_psd_mechanism.png", flush=True)
    print("#" * 68, flush=True)


if __name__ == "__main__":
    main()
