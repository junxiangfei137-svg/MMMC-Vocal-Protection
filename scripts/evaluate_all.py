"""Complete Evaluation Suite: Paper Table 1 + Figure 2 + Bonus (+15 pts) Real-World Channel Benchmark.

Outputs into `outputs/`:
1. `table1_evaluation.md`: Isolated Vocals & Reconstructed Full Songs across STOI, PESQ, SI-SDR, MOS.
2. `bonus_channel_robustness.md`: Quantitative comparison of Standard MMMC vs. Robust-MMMC under
   Lossless, MP3 128kbps, MP3 64kbps, Resampling, and Accompaniment Mix + Vocal Separation Purification!
3. `fig2_quadruplet_sample.png` & `bonus_psd_mechanism.png`: Ready-to-use report & PPT figures.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mmmc.attackers import FrozenVCAttackWrapper
from mmmc.data import MUSDB18VocalDataset
from mmmc.evaluation import (
    AudioProtectionEvaluator,
    plot_psd_mechanism_analysis,
    plot_quadruplet_spectrograms,
)
from mmmc.losses.eot_channel import RealWorldChannelEvaluator
from mmmc.models import WaveUNet1D


def load_protector(ckpt_path: Path, device: torch.device) -> WaveUNet1D:
    model = WaveUNet1D(eps_max=0.05).to(device)
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = WaveUNet1D(eps_max=ckpt.get("eps_max", 0.05)).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def evaluate_table1(
    model: WaveUNet1D,
    dataset: MUSDB18VocalDataset,
    attacker: FrozenVCAttackWrapper,
    evaluator: AudioProtectionEvaluator,
    device: torch.device,
    out_dir: Path,
) -> Dict[str, object]:
    agg = {
        "vocals_pres": {"STOI": 0.0, "PESQ": 0.0, "SI-SDR": 0.0, "MOS": 0.0},
        "vocals_deg": {"STOI": 0.0, "PESQ": 0.0, "SI-SDR": 0.0, "MOS": 0.0},
        "song_pres": {"STOI": 0.0, "PESQ": 0.0, "SI-SDR": 0.0, "MOS": 0.0},
        "song_deg": {"STOI": 0.0, "PESQ": 0.0, "SI-SDR": 0.0, "MOS": 0.0},
    }

    n = min(len(dataset), 20)
    # Select the most vocally active chunk in test set for crisp Figure 2 spectrogram visualization
    best_idx = max(range(n), key=lambda k: float(dataset[k]["vocal"].pow(2).mean().item()))  # type: ignore[union-attr]

    for i in range(n):
        item = dataset[i]
        v = item["vocal"].unsqueeze(0).to(device)  # type: ignore[union-attr]
        acc = item["accompaniment"].unsqueeze(0).to(device)  # type: ignore[union-attr]

        v_plus = model(v)
        v_prime = attacker(v)
        v_minus = attacker(v_plus)

        voc_res = evaluator.evaluate_quadruplet(v[0], v_plus[0], v_prime[0], v_minus[0])
        song_v = (v + acc).clamp(-1.0, 1.0)
        song_vp = (v_plus + acc).clamp(-1.0, 1.0)
        song_vprime = (v_prime + acc).clamp(-1.0, 1.0)
        song_vminus = (v_minus + acc).clamp(-1.0, 1.0)
        song_res = evaluator.evaluate_quadruplet(song_v[0], song_vp[0], song_vprime[0], song_vminus[0])

        for k in agg["vocals_pres"]:
            agg["vocals_pres"][k] += voc_res["preservation_v_vs_v_plus"][k]
            agg["vocals_deg"][k] += voc_res["degradation_v_prime_vs_v_minus"][k]
            agg["song_pres"][k] += song_res["preservation_v_vs_v_plus"][k]
            agg["song_deg"][k] += song_res["degradation_v_prime_vs_v_minus"][k]

        if i == best_idx:
            plot_quadruplet_spectrograms(
                v[0],
                v_plus[0],
                v_prime[0],
                v_minus[0],
                out_path=out_dir / "fig2_quadruplet_sample.png",
                title_prefix=f"MMMC Real Song Sample ({item['track_name']})",
            )

    avg = {sec: {k: round(val / max(1, n), 3) for k, val in d.items()} for sec, d in agg.items()}
    vp, vd = avg["vocals_pres"], avg["vocals_deg"]
    sp, sd = avg["song_pres"], avg["song_deg"]

    md = [
        "# Paper Table 1 Reproduction: MMMC Evaluation (Vocals & Reconstructed Full Songs)",
        "",
        "| Form | STOI (v+) ↑ | PESQ (v+) ↑ | SI-SDR (v+) ↑ | MOS (v+) ↑ | STOI (v-) ↓ | PESQ (v-) ↓ | SI-SDR (v-) ↓ | MOS (v-) ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **Vocals** | {vp['STOI']:.3f} | {vp['PESQ']:.3f} | {vp['SI-SDR']:.3f} | {vp['MOS']:.3f} | {vd['STOI']:.3f} | {vd['PESQ']:.3f} | {vd['SI-SDR']:.3f} | {vd['MOS']:.3f} |",
        f"| **Reconstructed** | {sp['STOI']:.3f} | {sp['PESQ']:.3f} | {sp['SI-SDR']:.3f} | {sp['MOS']:.3f} | {sd['STOI']:.3f} | {sd['PESQ']:.3f} | {sd['SI-SDR']:.3f} | {sd['MOS']:.3f} |",
    ]
    (out_dir / "table1_evaluation.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return avg


@torch.no_grad()
def evaluate_bonus_robustness(
    std_model: WaveUNet1D,
    rob_model: WaveUNet1D,
    dataset: MUSDB18VocalDataset,
    attacker: FrozenVCAttackWrapper,
    evaluator: AudioProtectionEvaluator,
    device: torch.device,
    out_dir: Path,
) -> Dict[str, object]:
    channel_eval = RealWorldChannelEvaluator()
    scenarios = ["none", "mp3_128k", "mp3_64k", "resample", "vocal_sep"]
    n = min(len(dataset), 12)
    report_rows = [
        "# Bonus (+15 pts) Real-World Music Channel Robustness Benchmark",
        "",
        "| Channel Attack Scenario | Model | Cloned STOI (v-) ↓ | Cloned PESQ (v-) ↓ | Cloned SI-SDR (v-) ↓ | Cloned MOS (v-) ↓ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    summary: Dict[str, object] = {}

    for sc in scenarios:
        for label, mdl in [("Standard MMMC", std_model), ("Robust-MMMC (Ours)", rob_model)]:
            deg_sum = {"STOI": 0.0, "PESQ": 0.0, "SI-SDR": 0.0, "MOS": 0.0}
            for i in range(n):
                item = dataset[i]
                v = item["vocal"].unsqueeze(0).to(device)  # type: ignore[union-attr]
                acc = item["accompaniment"].unsqueeze(0).to(device)  # type: ignore[union-attr]
                v_plus = mdl(v)
                v_transmitted = channel_eval.apply(v_plus, attack_type=sc, accompaniment=acc)
                v_prime = attacker(v)
                v_minus = attacker(v_transmitted)
                d_res = evaluator.evaluate_pair(v_prime[0], v_minus[0])
                for k in deg_sum:
                    deg_sum[k] += d_res[k]

            avg_d = {k: round(val / max(1, n), 3) for k, val in deg_sum.items()}
            summary[f"{sc}_{label}"] = avg_d
            report_rows.append(
                f"| `{sc}` | **{label}** | {avg_d['STOI']:.3f} | {avg_d['PESQ']:.3f} | {avg_d['SI-SDR']:.3f} | {avg_d['MOS']:.3f} |"
            )

    # Export PSD Mechanism Chart on first sample
    v0 = dataset[0]["vocal"].unsqueeze(0).to(device)  # type: ignore[union-attr]
    plot_psd_mechanism_analysis(
        v0[0],
        std_model(v0)[0],
        rob_model(v0)[0],
        out_path=out_dir / "bonus_psd_mechanism.png",
    )

    (out_dir / "bonus_channel_robustness.md").write_text("\n".join(report_rows), encoding="utf-8")
    print("\n" + "\n".join(report_rows))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Table 1 + Figure 2 + Bonus Robustness Evaluations.")
    parser.add_argument("--data-dir", type=str, default="data/musdb18_demo")
    parser.add_argument("--std-ckpt", type=str, default="checkpoints/mmmc_standard.pt")
    parser.add_argument("--rob-ckpt", type=str, default="checkpoints/mmmc_robust.pt")
    parser.add_argument("--offline-losses", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = MUSDB18VocalDataset(root_dir=ROOT / args.data_dir, split="test")
    attacker = FrozenVCAttackWrapper().to(device)
    evaluator = AudioProtectionEvaluator(use_pretrained_squim=not args.offline_losses)

    std_model = load_protector(ROOT / args.std_ckpt, device)
    rob_model = load_protector(ROOT / args.rob_ckpt, device)

    t1 = evaluate_table1(std_model, dataset, attacker, evaluator, device, out_dir)
    bonus = evaluate_bonus_robustness(std_model, rob_model, dataset, attacker, evaluator, device, out_dir)

    (out_dir / "full_evaluation_summary.json").write_text(
        json.dumps({"table1": t1, "bonus_robustness": bonus}, indent=2), encoding="utf-8"
    )
    print(f"\n[Done] All tables and figures saved to: {out_dir}")


if __name__ == "__main__":
    main()
