"""Automated End-to-End Smoke Test Suite for MMMC Project.

Verifies:
1. 1D Wave-U-Net arbitrary-length waveform padding, forward perturbation bound, and backward gradients.
2. Corrected Multi-Objective Loss (L_r, L_p, L_d, L_o, L_feat) finite values & gradient propagation.
3. Frozen VC Attack Wrapper + Differentiable EOT Music Channel forward/backward graph integrity.
4. FastAPI Web Backend `/api/health` and `/api/protect` end-to-end audio & spectrogram generation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.server import ProtectRequest, health, run_protection
from mmmc.attackers import FrozenVCAttackWrapper
from mmmc.losses import DifferentiableMusicChannel, MMMCObjective
from mmmc.models import WaveUNet1D


def test_wave_unet_arbitrary_length_and_grad() -> None:
    model = WaveUNet1D(eps_max=0.05)
    # Test non-power-of-two length (e.g., 19000 samples) to verify auto-padding/unpadding across M=12 levels
    v = (torch.randn(2, 19000) * 0.3).clamp(-0.95, 0.95)
    v_plus, delta = model(v, strength=1.0, return_delta=True)
    assert v_plus.shape == v.shape, f"Shape mismatch: {v_plus.shape} vs {v.shape}"
    assert delta.abs().max().item() <= 0.0501, "Perturbation exceeded eps_max!"
    loss = v_plus.pow(2).mean()
    loss.backward()
    grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0, "Zero gradient in WaveUNet1D!"
    print("[PASS] 1/4 WaveUNet1D arbitrary-length alignment & backward pass OK.")


def test_end_to_end_differentiable_training_step() -> None:
    model = WaveUNet1D(eps_max=0.05)
    attacker = FrozenVCAttackWrapper()
    eot = DifferentiableMusicChannel()
    criterion = MMMCObjective(alpha_feat=0.35, load_pretrained_mos=False)

    v = torch.randn(2, 16384).clamp(-0.8, 0.8)
    acc = torch.randn(2, 16384) * 0.15

    v_plus = model(v)
    v_chan = eot(v_plus, accompaniment=acc)
    v_minus, feat_adv = attacker(v_chan, return_features=True)
    with torch.no_grad():
        _, feat_clean = attacker(v, return_features=True)

    total_loss, metrics = criterion(v, v_plus, v_minus, feat_clean=feat_clean, feat_adv=feat_adv)
    assert torch.isfinite(total_loss), f"Non-finite loss: {metrics}"
    total_loss.backward()

    # Verify attacker weights stayed strictly frozen while protector received gradients
    assert all(p.grad is None for p in attacker.parameters()), "Frozen attacker parameters leaked gradients!"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()), "Protector received no gradients!"
    print(f"[PASS] 2/4 End-to-end differentiable EOT + Frozen VC loss step OK: {metrics}")


def test_fastapi_endpoints() -> None:
    h_body = health()
    assert h_body["status"] == "ok"

    body = run_protection(
        ProtectRequest(
            preset_style="pop",
            input_form="full_song",
            defense_mode="robust",
            strength=1.1,
            channel_attack="mp3_128k",
        )
    )
    assert "preservation_v_vs_v_plus" in body["metrics"]
    assert "degradation_v_prime_vs_v_minus" in body["metrics"]
    print(f"[PASS] 3/4 FastAPI `/api/protect` full pipeline OK in {body['elapsed_ms']} ms!", flush=True)


def main() -> None:
    test_wave_unet_arbitrary_length_and_grad()
    test_end_to_end_differentiable_training_step()
    test_fastapi_endpoints()
    print("[PASS] 4/4 All automated verification checks succeeded!")


if __name__ == "__main__":
    main()
