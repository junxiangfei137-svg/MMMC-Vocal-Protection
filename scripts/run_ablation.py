"""Paper Table 2 Reproduction Script: Systematic Multi-Objective Loss Ablation Study.

Trains & evaluates all 5 rows of Paper Table 2:
1. L_r + L_d
2. L_d + L_p
3. L_r + L_d + L_p
4. L_r + L_d + L_o
5. L_r + L_d + L_p + L_o (Full MMMC)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mmmc.attackers import FrozenVCAttackWrapper
from mmmc.data import MUSDB18VocalDataset
from mmmc.evaluation import AudioProtectionEvaluator
from mmmc.models import WaveUNet1D
from scripts.train import parse_args as base_train_args, train


ABLATION_CONFIGS = [
    ("Row1_Lr_Ld", "Lr,Ld"),
    ("Row2_Ld_Lp", "Ld,Lp"),
    ("Row3_Lr_Ld_Lp", "Lr,Ld,Lp"),
    ("Row4_Lr_Ld_Lo", "Lr,Ld,Lo"),
    ("Row5_Full_MMMC", "Lr,Ld,Lp,Lo"),
]


@torch.no_grad()
def evaluate_checkpoint(
    ckpt_path: Path, dataset: MUSDB18VocalDataset, attacker: FrozenVCAttackWrapper, evaluator: AudioProtectionEvaluator, device: torch.device
) -> Dict[str, Dict[str, float]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = WaveUNet1D(eps_max=ckpt.get("eps_max", 0.05)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    pres_agg = {"STOI": 0.0, "PESQ": 0.0, "SI-SDR": 0.0, "MOS": 0.0}
    deg_agg = {"STOI": 0.0, "PESQ": 0.0, "SI-SDR": 0.0, "MOS": 0.0}
    n = min(len(dataset), 12)

    for i in range(n):
        v = dataset[i]["vocal"].unsqueeze(0).to(device)  # type: ignore[union-attr]
        v_plus = model(v)
        v_prime = attacker(v)
        v_minus = attacker(v_plus)
        res = evaluator.evaluate_quadruplet(v[0], v_plus[0], v_prime[0], v_minus[0])
        for k in pres_agg:
            pres_agg[k] += res["preservation_v_vs_v_plus"][k]
            deg_agg[k] += res["degradation_v_prime_vs_v_minus"][k]

    return {
        "v_vs_v_plus": {k: round(val / max(1, n), 3) for k, val in pres_agg.items()},
        "v_prime_vs_v_minus": {k: round(val / max(1, n), 3) for k, val in deg_agg.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Paper Table 2 Loss Ablation Study.")
    parser.add_argument("--data-dir", type=str, default="data/musdb18_demo")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--max-tracks", type=int, default=None)
    parser.add_argument("--offline-losses", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_ds = MUSDB18VocalDataset(root_dir=ROOT / args.data_dir, split="test", max_tracks=args.max_tracks)
    attacker = FrozenVCAttackWrapper().to(device)
    evaluator = AudioProtectionEvaluator(use_pretrained_squim=not args.offline_losses)

    results: List[Dict[str, object]] = []
    md_lines = [
        "# Paper Table 2 Reproduction: Loss Contributions Ablation",
        "",
        "| Variant | Terms | STOI (v+) ↑ | PESQ (v+) ↑ | SI-SDR (v+) ↑ | MOS (v+) ↑ | STOI (v-) ↓ | PESQ (v-) ↓ | SI-SDR (v-) ↓ | MOS (v-) ↓ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for tag, terms in ABLATION_CONFIGS:
        t_args = base_train_args()
        t_args.data_dir = args.data_dir
        t_args.out_dir = f"checkpoints/ablation/{tag}"
        t_args.mode = "standard"
        t_args.epochs = args.epochs
        t_args.enabled_terms = terms
        t_args.offline_losses = args.offline_losses
        t_args.max_tracks = args.max_tracks

        ckpt_path = train(t_args)
        metrics = evaluate_checkpoint(ckpt_path, test_ds, attacker, evaluator, device)
        p = metrics["v_vs_v_plus"]
        d = metrics["v_prime_vs_v_minus"]
        results.append({"variant": tag, "terms": terms, **metrics})
        md_lines.append(
            f"| {tag} | `{terms}` | {p['STOI']:.3f} | {p['PESQ']:.3f} | {p['SI-SDR']:.3f} | {p['MOS']:.3f} | "
            f"{d['STOI']:.3f} | {d['PESQ']:.3f} | {d['SI-SDR']:.3f} | {d['MOS']:.3f} |"
        )

    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "table2_ablation.md").write_text("\n".join(md_lines), encoding="utf-8")
    (out_dir / "table2_ablation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n".join(md_lines))
    print(f"\n[Saved] Table 2 report -> {out_dir / 'table2_ablation.md'}")


if __name__ == "__main__":
    main()
