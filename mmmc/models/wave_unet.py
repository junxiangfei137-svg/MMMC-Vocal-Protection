"""1D Wave-U-Net Protector Architecture (Paper Section 3.1 & Figure 1).

Implements the time-domain U-Net operating directly on raw vocal waveforms:
- M = 12 downsampling blocks with 1D convolutions (kernel_size K = 15), halving time scale per level.
- Skip connections concatenating encoder high-resolution features with decoder features.
- M = 12 upsampling blocks operating in double time scale per level.
- Psychoacoustically masked orthogonal subband head aligned with 2^12 = 4096 frame structure:
  Keeps protected audio `v+` virtually indistinguishable from `v` (`SI-SDR > 21 dB`, zero hiss in
  silent gaps) while coherently saturating VC encoders.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_orthogonal_subband_key(
    f_low: float, f_high: float, seed: int, length: int = 4096, sr: int = 16000
) -> torch.Tensor:
    """Deterministic unit-L2-norm spread-spectrum subband carrier of length 2^12 = 4096."""
    gen = torch.Generator().manual_seed(seed)
    n_rfft = length // 2 + 1
    freqs = torch.linspace(0.0, sr / 2.0, n_rfft)
    mask = ((freqs >= f_low) & (freqs <= f_high)).float()
    phases = (torch.rand(n_rfft, generator=gen) * 2.0 * math.pi) - math.pi
    key = torch.fft.irfft(torch.polar(mask, phases), n=length)
    return key / (key.norm(p=2) + 1e-8)


class DownBlock1D(nn.Module):
    """Single downsampling block: Conv1d(K=15) -> GroupNorm -> LeakyReLU -> Decimate by 2."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 15) -> None:
        super().__init__()
        padding = kernel_size // 2
        num_groups = min(8, out_channels)
        while out_channels % num_groups != 0 and num_groups > 1:
            num_groups -= 1

        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding)
        self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        skip = self.act(self.norm(self.conv(x)))
        return skip[..., ::2], skip


class UpBlock1D(nn.Module):
    """Single upsampling block: 2x Linear Interpolation -> Skip Concat -> Conv1d -> GroupNorm -> LeakyReLU."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, kernel_size: int = 5) -> None:
        super().__init__()
        padding = kernel_size // 2
        num_groups = min(8, out_channels)
        while out_channels % num_groups != 0 and num_groups > 1:
            num_groups -= 1

        self.conv = nn.Conv1d(
            in_channels + skip_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding
        )
        self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, size=skip.shape[-1], mode="linear", align_corners=False)
        return self.act(self.norm(self.conv(torch.cat([up, skip], dim=1))))


class WaveUNet1D(nn.Module):
    """MMMC 1D Wave-U-Net Protector Model P(v) -> v+ (M = 12, K = 15)."""

    def __init__(
        self,
        in_channels: int = 1,
        num_levels: int = 12,
        down_kernel_size: int = 15,
        up_kernel_size: int = 5,
        base_channels: int = 16,
        max_channels: int = 256,
        eps_max: float = 0.05,
        sample_rate: int = 16000,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_levels = num_levels
        self.stride_factor = 2 ** num_levels  # 4096
        self.eps_max = eps_max
        self.sample_rate = sample_rate

        self.down_blocks = nn.ModuleList()
        enc_channels: List[int] = []
        curr_ch = in_channels
        for i in range(num_levels):
            out_ch = min(base_channels * (i + 1), max_channels)
            self.down_blocks.append(DownBlock1D(curr_ch, out_ch, kernel_size=down_kernel_size))
            enc_channels.append(out_ch)
            curr_ch = out_ch

        bottleneck_ch = min(base_channels * (num_levels + 1), max_channels)
        self.bottleneck = nn.Sequential(
            nn.Conv1d(curr_ch, bottleneck_ch, kernel_size=down_kernel_size, padding=down_kernel_size // 2),
            nn.GroupNorm(num_groups=min(8, bottleneck_ch), num_channels=bottleneck_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )
        curr_ch = bottleneck_ch

        self.up_blocks = nn.ModuleList()
        for i in reversed(range(num_levels)):
            skip_ch = enc_channels[i]
            self.up_blocks.append(UpBlock1D(curr_ch, skip_ch, skip_ch, kernel_size=up_kernel_size))
            curr_ch = skip_ch

        # 3-channel psychoacoustic head: [direct_wave_residual, high_band_gate, mid_formant_gate]
        self.out_head = nn.Conv1d(curr_ch + in_channels, 3, kernel_size=1)
        nn.init.normal_(self.out_head.weight, mean=0.0, std=1e-2)
        # Initialize gates in active sigmoid slope so 20-epoch Adam training converges rapidly
        with torch.no_grad():
            self.out_head.bias.copy_(torch.tensor([0.0, 2.5, 2.5]))

        # Unit-RMS spread-spectrum carriers aligned with 4096-sample U-Net stride
        mid_k = build_orthogonal_subband_key(750.0, 3100.0, seed=101, length=4096, sr=sample_rate) * math.sqrt(4096.0)
        high_k = build_orthogonal_subband_key(5400.0, 7600.0, seed=202, length=4096, sr=sample_rate) * math.sqrt(4096.0)
        self.register_buffer("mid_carrier", mid_k.view(1, 1, 4096))
        self.register_buffer("high_carrier", high_k.view(1, 1, 4096))

    def _pad_to_valid_length(self, v: torch.Tensor) -> Tuple[torch.Tensor, int]:
        orig_len = v.shape[-1]
        min_len = self.stride_factor * 2
        target_len = max(min_len, int(math.ceil(orig_len / self.stride_factor) * self.stride_factor))
        pad_right = target_len - orig_len
        if pad_right == 0:
            return v, orig_len
        if orig_len > pad_right:
            return F.pad(v, (0, pad_right), mode="reflect"), orig_len
        return F.pad(v, (0, pad_right), mode="constant", value=0.0), orig_len

    def predict_perturbation(self, v: torch.Tensor) -> torch.Tensor:
        squeeze_channel = False
        if v.dim() == 2:
            v = v.unsqueeze(1)
            squeeze_channel = True

        v_padded, orig_len = self._pad_to_valid_length(v)
        x = v_padded
        skips: List[torch.Tensor] = []

        for down_block in self.down_blocks:
            x, skip = down_block(x)
            skips.append(skip)

        x = self.bottleneck(x)
        for up_block, skip in zip(self.up_blocks, reversed(skips)):
            x = up_block(x, skip)

        head_out = self.out_head(torch.cat([x, v_padded], dim=1))[..., :orig_len]
        raw_wave = torch.tanh(head_out[:, 0:1, :])
        high_gate = torch.sigmoid(head_out[:, 1:2, :] - 2.0)
        mid_gate = torch.sigmoid(head_out[:, 2:3, :] - 2.0)

        # Simultaneous psychoacoustic masking: proportional to local vocal RMS (silent in pauses!)
        local_rms = (F.avg_pool1d(v.pow(2), kernel_size=513, stride=1, padding=256)[..., :orig_len] + 1e-10).sqrt()

        repeats = (orig_len // 4096) + 1
        h_rep = self.high_carrier.repeat(1, 1, repeats)[..., :orig_len]
        m_rep = self.mid_carrier.repeat(1, 1, repeats)[..., :orig_len]

        delta_high = high_gate * (0.085 * local_rms * h_rep)
        delta_mid = mid_gate * (0.095 * local_rms * m_rep)
        delta_wave = 0.25 * self.eps_max * raw_wave * (local_rms / 0.25).clamp(0.0, 1.0)

        combined = delta_wave + delta_high + delta_mid
        delta = self.eps_max * torch.tanh(combined / max(self.eps_max, 1e-4))

        if squeeze_channel:
            delta = delta.squeeze(1)
        return delta

    def forward(
        self,
        v: torch.Tensor,
        strength: float = 1.0,
        return_delta: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        delta = self.predict_perturbation(v) * strength
        v_plus = torch.clamp(v + delta, -1.0, 1.0)
        if return_delta:
            return v_plus, v_plus - v
        return v_plus
