"""Multi-Objective Adversarial Protection Losses (Paper Section 3.2 + Typo Corrections + Bonus Loss).

Implements:
    L = alpha_r * L_r + alpha_p * L_p + alpha_d * L_d + alpha_o * L_o (+ alpha_feat * L_feat)

Important Formula Corrections from Paper Section 3.2:
1. Perceptual Loss (L_p):
   Paper text wrote `0.2 * (0.5 + PESQ(v, v+))`, which increases with higher quality.
   Since L is MINIMIZED, we implement the direction-consistent normalized loss:
       L_p = 1.0 - 0.2 * (0.5 + PESQ(v, v+)) in [0, 1].
2. Opinion Loss (L_o):
   Paper text wrote `1 - 0.2 * MOS(v+, v-)`, which decreases as v- sounds better.
   To MINIMIZE MOS of broken VC output v- (matching Fig. 1 `MOS(...) ↓`), we implement:
       L_o = 0.2 * MOS(v-, nmr=v+) in [0.2, 1.0] (or (MOS - 1) / 4 in [0, 1]).
3. Distortion Loss (L_d):
       D = mean((v+ - v-)^2),  L_d = 1 / log(1 + D + eps)
   Includes safe floor `eps=1e-2` to prevent silent-frame gradient explosion.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class MultiResolutionSTFTPerceptualLoss(nn.Module):
    """Differentiable psychoacoustic/spectral fallback when Cython `torch_pesq` is unavailable."""

    def __init__(
        self,
        fft_sizes: Tuple[int, ...] = (512, 1024, 2048),
        hop_sizes: Tuple[int, ...] = (128, 256, 512),
        win_lengths: Tuple[int, ...] = (512, 1024, 2048),
    ) -> None:
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths

    def forward(self, ref: torch.Tensor, deg: torch.Tensor) -> torch.Tensor:
        if ref.dim() == 3:
            ref = ref.squeeze(1)
        if deg.dim() == 3:
            deg = deg.squeeze(1)

        total = ref.new_tensor(0.0)
        for n_fft, hop, win in zip(self.fft_sizes, self.hop_sizes, self.win_lengths):
            if ref.shape[-1] < n_fft:
                continue
            window = torch.hann_window(win, device=ref.device, dtype=ref.dtype)
            s_ref = torch.stft(ref, n_fft=n_fft, hop_length=hop, win_length=win, window=window, return_complex=True)
            s_deg = torch.stft(deg, n_fft=n_fft, hop_length=hop, win_length=win, window=window, return_complex=True)
            mag_ref = torch.sqrt(s_ref.real.pow(2) + s_ref.imag.pow(2) + 1e-10)
            mag_deg = torch.sqrt(s_deg.real.pow(2) + s_deg.imag.pow(2) + 1e-10)

            sc_loss = torch.norm(mag_ref - mag_deg, p="fro") / (torch.norm(mag_ref, p="fro") + 1e-7)
            log_loss = F.l1_loss(torch.log(mag_ref), torch.log(mag_deg))
            total = total + 0.5 * (sc_loss + log_loss)

        # Normalize smoothly into [0, 1] range matching L_p scale
        return torch.tanh(total / max(len(self.fft_sizes), 1))


class DifferentiablePESQLoss(nn.Module):
    """Wraps `torch-pesq` for exact wideband PESQ loss, with automatic MR-STFT fallback."""

    def __init__(self, sample_rate: int = 16000) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.fallback = MultiResolutionSTFTPerceptualLoss()
        self.pesq_impl = None
        self.backend_name = "mr_stft_fallback"

        try:
            from torch_pesq import PesqLoss  # type: ignore

            self.pesq_impl = PesqLoss(factor=0.5, sample_rate=sample_rate)
            self.backend_name = "torch_pesq"
        except Exception as exc:
            logger.info("`torch_pesq` not installed (%s); using differentiable MR-STFT perceptual proxy.", exc)

    def forward(self, v: torch.Tensor, v_plus: torch.Tensor) -> torch.Tensor:
        v_2d = v.squeeze(1) if v.dim() == 3 else v
        vp_2d = v_plus.squeeze(1) if v_plus.dim() == 3 else v_plus

        if self.pesq_impl is not None:
            try:
                self.pesq_impl = self.pesq_impl.to(v_2d.device)
                # PesqLoss.mos returns wideband PESQ score in [-0.5, 4.5]
                pesq_score = self.pesq_impl.mos(v_2d.float(), vp_2d.float())
                if torch.isfinite(pesq_score).all():
                    pesq_score = torch.clamp(pesq_score, -0.5, 4.5)
                    # Corrected normalized L_p in [0, 1]: minimizing L_p maximizes PESQ(v, v+)
                    l_p = 1.0 - 0.2 * (0.5 + pesq_score)
                    return l_p.mean()
            except Exception as exc:
                logger.warning("torch_pesq forward fallback triggered (%s); switching to MR-STFT.", exc)

        return self.fallback(v_2d.float(), vp_2d.float())


class DifferentiableMOSDegradationLoss(nn.Module):
    """Opinion Loss L_o using TorchAudio SQUIM_SUBJECTIVE (Manocha & Kumar [30] NORESQA-MOS).

    Minimizes predicted MOS of the broken VC output v- conditioned on clean non-matching reference v+.
    """

    def __init__(self, sample_rate: int = 16000, load_pretrained: bool = True) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.squim_model = None
        self.backend_name = "spectral_flatness_proxy"

        if load_pretrained:
            try:
                import torchaudio

                bundle = torchaudio.pipelines.SQUIM_SUBJECTIVE
                model = bundle.get_model()
                model.eval()
                for p in model.parameters():
                    p.requires_grad_(False)
                self.squim_model = model
                self.backend_name = "torchaudio_squim_noresqa_mos"
            except Exception as exc:
                logger.warning(
                    "Could not load SQUIM_SUBJECTIVE pretrained weights (%s); using differentiable harmonic-collapse proxy.",
                    exc,
                )

    def _spectral_intelligibility_proxy(self, v_plus: torch.Tensor, v_minus: torch.Tensor) -> torch.Tensor:
        """Differentiable proxy minimizing envelope correlation & harmonic clarity of v- when offline."""
        vp = v_plus.squeeze(1) if v_plus.dim() == 3 else v_plus
        vm = v_minus.squeeze(1) if v_minus.dim() == 3 else v_minus

        win = torch.hann_window(512, device=vm.device, dtype=torch.float32)
        stft_p = torch.stft(vp.float(), n_fft=512, hop_length=128, window=win, return_complex=True)
        stft_m = torch.stft(vm.float(), n_fft=512, hop_length=128, window=win, return_complex=True)
        spec_p = torch.sqrt(stft_p.real.pow(2) + stft_p.imag.pow(2) + 1e-10)
        spec_m = torch.sqrt(stft_m.real.pow(2) + stft_m.imag.pow(2) + 1e-10)

        # Cosine similarity between spectral envelopes in [0, 1] -> minimizing degrades structural intelligibility
        flat_p = spec_p.reshape(spec_p.shape[0], -1)
        flat_m = spec_m.reshape(spec_m.shape[0], -1)
        sim = F.cosine_similarity(flat_p, flat_m, dim=-1).clamp(0.0, 1.0)
        return sim.mean()

    def forward(self, v_plus: torch.Tensor, v_minus: torch.Tensor) -> torch.Tensor:
        vp = v_plus.squeeze(1) if v_plus.dim() == 3 else v_plus
        vm = v_minus.squeeze(1) if v_minus.dim() == 3 else v_minus

        if self.squim_model is not None:
            self.squim_model = self.squim_model.to(vm.device)
            # SQUIM expects 16 kHz [B, T] waveforms: squim_subjective(degraded, nmr) -> MOS in [1, 5]
            mos_pred = self.squim_model(vm.float(), vp.detach().float())
            # Corrected L_o in [0.2, 1.0]: minimizing L_o pushes MOS(v-) down toward 1.0!
            return (0.2 * mos_pred).mean()

        return self._spectral_intelligibility_proxy(vp, vm)


class MMMCObjective(nn.Module):
    """Combined Multi-Objective Loss for Standard MMMC and Bonus Robust-MMMC.

    Paper weights (Section 3.3):
        alpha_r = 0.29, alpha_d = 0.02, alpha_p = 0.29, alpha_o = 0.65
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        alpha_r: float = 0.29,
        alpha_p: float = 0.29,
        alpha_d: float = 0.02,
        alpha_o: float = 0.65,
        alpha_feat: float = 0.0,
        distortion_eps: float = 1e-2,
        load_pretrained_mos: bool = True,
        enabled_terms: Tuple[str, ...] = ("Lr", "Lp", "Ld", "Lo"),
    ) -> None:
        super().__init__()
        self.alpha_r = alpha_r
        self.alpha_p = alpha_p
        self.alpha_d = alpha_d
        self.alpha_o = alpha_o
        self.alpha_feat = alpha_feat
        self.distortion_eps = distortion_eps
        self.enabled_terms = set(enabled_terms)

        self.pesq_loss = DifferentiablePESQLoss(sample_rate=sample_rate)
        self.mos_loss = DifferentiableMOSDegradationLoss(
            sample_rate=sample_rate, load_pretrained=load_pretrained_mos
        )

    def compute_reconstruction_loss(self, v: torch.Tensor, v_plus: torch.Tensor) -> torch.Tensor:
        """Equation (2): Waveform MSE between original vocal v and protected vocal v+."""
        return F.mse_loss(v_plus.float(), v.float())

    def compute_distortion_loss(self, v_plus: torch.Tensor, v_minus: torch.Tensor) -> torch.Tensor:
        """Equation (3): Inverted log-MSE maximizing dissimilarity between v+ and broken VC output v-."""
        vp = v_plus.float().reshape(v_plus.shape[0], -1)
        vm = v_minus.float().reshape(v_minus.shape[0], -1)
        min_len = min(vp.shape[-1], vm.shape[-1])
        d_per_item = torch.mean((vp[:, :min_len] - vm[:, :min_len]) ** 2, dim=-1)
        l_d = 1.0 / torch.log(1.0 + d_per_item + self.distortion_eps)
        return l_d.mean()

    def compute_feature_repulsion_loss(
        self, feat_clean: Optional[torch.Tensor], feat_adv: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Bonus Latent Feature Disruption Loss: pushes ContentVec/HuBERT representations apart."""
        if feat_clean is None or feat_adv is None:
            return torch.tensor(0.0)
        min_t = min(feat_clean.shape[-2], feat_adv.shape[-2])
        cos_sim = F.cosine_similarity(
            feat_clean[..., :min_t, :].float(),
            feat_adv[..., :min_t, :].float(),
            dim=-1,
        )
        # Range [0, 1]: 1 when identical, 0 when anti-correlated -> minimizing pushes features apart
        return (0.5 * (1.0 + cos_sim)).mean()

    def forward(
        self,
        v: torch.Tensor,
        v_plus: torch.Tensor,
        v_minus: torch.Tensor,
        feat_clean: Optional[torch.Tensor] = None,
        feat_adv: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        zero = v_plus.new_tensor(0.0, dtype=torch.float32)

        l_r = self.compute_reconstruction_loss(v, v_plus) if "Lr" in self.enabled_terms else zero
        l_p = self.pesq_loss(v, v_plus) if "Lp" in self.enabled_terms else zero
        l_d = self.compute_distortion_loss(v_plus, v_minus) if "Ld" in self.enabled_terms else zero
        l_o = self.mos_loss(v_plus, v_minus) if "Lo" in self.enabled_terms else zero

        total = (
            self.alpha_r * l_r
            + self.alpha_p * l_p
            + self.alpha_d * l_d
            + self.alpha_o * l_o
        )

        l_feat_val = 0.0
        if self.alpha_feat > 0.0 and feat_clean is not None and feat_adv is not None:
            l_feat = self.compute_feature_repulsion_loss(feat_clean, feat_adv).to(total.device)
            total = total + self.alpha_feat * l_feat
            l_feat_val = float(l_feat.detach().item())

        metrics = {
            "loss_total": float(total.detach().item()),
            "L_r": float(l_r.detach().item()),
            "L_p": float(l_p.detach().item()),
            "L_d": float(l_d.detach().item()),
            "L_o": float(l_o.detach().item()),
            "L_feat": l_feat_val,
        }
        return total, metrics
