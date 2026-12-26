"""FastAPI Backend Server for MMMC Vocal Cloning Defense System (Local & Huawei Cloud Ready).

Start command:
    uvicorn app.server:app --host 0.0.0.0 --port 8000
"""

import base64
import io
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mmmc.attackers import FrozenVCAttackWrapper
from mmmc.data import load_audio_mono, save_audio_mono, synthesize_demo_song_stems
from mmmc.evaluation import (
    AudioProtectionEvaluator,
    plot_psd_mechanism_analysis,
    plot_quadruplet_spectrograms,
)
from mmmc.losses.eot_channel import RealWorldChannelEvaluator
from mmmc.models import WaveUNet1D

STATIC_DIR = Path(__file__).resolve().parent / "static"
RUNTIME_DIR = ROOT / "outputs" / "web_sessions"
try:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    _probe = RUNTIME_DIR / ".write_probe"
    _probe.write_text("ok", encoding="utf-8")
    _probe.unlink(missing_ok=True)
except Exception:
    RUNTIME_DIR = Path(tempfile.gettempdir()) / "mmmc_web_sessions"
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="My Music My Choice (MMMC) — 歌声抗克隆主动防御系统",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/sessions", StaticFiles(directory=str(RUNTIME_DIR)), name="sessions")


class ProtectRequest(BaseModel):
    audio_b64: Optional[str] = Field(default=None, description="Base64-encoded WAV audio from browser.")
    preset_style: str = Field(default="pop", description="Preset track style (`pop`, `rock`, `ballad`) when audio_b64 is omitted.")
    input_form: str = Field(default="full_song", description="`vocal` (isolated vocal) or `full_song` (reconstructed song).")
    defense_mode: str = Field(default="standard", description="`standard` (Original MMMC) or `robust` (Bonus EOT Robust-MMMC).")
    strength: float = Field(default=1.0, ge=0.1, le=2.5, description="Adversarial perturbation scale multiplier.")
    channel_attack: str = Field(
        default="none",
        description="Real-world channel simulation (`none`, `mp3_128k`, `mp3_64k`, `resample`, `vocal_sep`).",
    )


class EngineState:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.sample_rate = 16000
        self.std_ckpt_path = ROOT / "checkpoints" / "mmmc_standard.pt"
        self.rob_ckpt_path = ROOT / "checkpoints" / "mmmc_robust.pt"

        self.std_model = WaveUNet1D(eps_max=0.05).to(self.device)
        self.rob_model = WaveUNet1D(eps_max=0.05).to(self.device)
        self.std_loaded = self._load_if_exists(self.std_model, self.std_ckpt_path, robust_profile=False)
        self.rob_loaded = self._load_if_exists(self.rob_model, self.rob_ckpt_path, robust_profile=True)

        self.attacker = FrozenVCAttackWrapper(sample_rate=self.sample_rate).to(self.device)
        self.channel_eval = RealWorldChannelEvaluator(sample_rate=self.sample_rate)
        # Default fast offline-ready evaluator so Web UI responds in <1s without blocking on large downloads
        self.evaluator = AudioProtectionEvaluator(sample_rate=self.sample_rate, use_pretrained_squim=False)

    def _load_if_exists(self, model: WaveUNet1D, path: Path, robust_profile: bool = False) -> bool:
        if path.exists():
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
            eps_max = ckpt.get("eps_max", 0.05)
            model.eps_max = eps_max
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
            model.eval()
            return True
        # Calibrated psychoacoustic subband initialization before full GPU training (`scripts/train.py`)
        with torch.no_grad():
            torch.nn.init.normal_(model.out_head.weight, mean=0.0, std=0.02)
            if not robust_profile:
                # Standard MMMC: activates high-band carrier (channel 1), low formant modulation (channel 2)
                model.out_head.bias.copy_(torch.tensor([0.0, 5.5, -4.0], device=self.device))
            else:
                # Robust-MMMC: activates formant-anchored modulation (channel 2) + moderate high-band (channel 1)
                model.out_head.bias.copy_(torch.tensor([0.0, 0.2, 5.5], device=self.device))
        model.eval()
        return False

    def reload_checkpoints(self) -> None:
        self.std_loaded = self._load_if_exists(self.std_model, self.std_ckpt_path, robust_profile=False)
        self.rob_loaded = self._load_if_exists(self.rob_model, self.rob_ckpt_path, robust_profile=True)


ENGINE = EngineState()


def _load_real_musdb_preset(style: str, sr: int = 16000) -> Optional[Dict[str, torch.Tensor]]:
    """Loads vocally rich real human singing + band accompaniment from `data/musdb18_hq` when present."""
    hq_dir = ROOT / "data" / "musdb18_hq"
    if not hq_dir.exists():
        return None
    vocal_files = sorted(hq_dir.glob("*/vocals.wav"))
    if not vocal_files:
        return None

    # Rank candidate tracks by vocal RMS energy so presets always play clear, active human singing!
    scored = []
    for vf in vocal_files[:35]:
        try:
            vw, _ = load_audio_mono(vf, target_sr=sr)
            rms = float(vw.pow(2).mean().sqrt().item())
            if rms > 0.04:
                scored.append((rms, vf, vw))
        except Exception:
            continue
    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    pick_map = {"pop": 0, "rock": min(1, len(scored) - 1), "ballad": min(2, len(scored) - 1)}
    _, chosen_vf, vocal_wav = scored[pick_map.get(style, 0)]
    acc_file = chosen_vf.parent / "accompaniment.wav"
    acc_wav, _ = load_audio_mono(acc_file, target_sr=sr) if acc_file.exists() else (torch.zeros_like(vocal_wav), sr)
    m = min(vocal_wav.shape[-1], acc_wav.shape[-1], sr * 7)
    return {"vocal": vocal_wav[:m], "accompaniment": acc_wav[:m]}


def _separate_uploaded_song(mix_wav: torch.Tensor, sr: int = 16000) -> Dict[str, torch.Tensor]:
    """Lightweight harmonic-band vocal / accompaniment splitter for arbitrary uploaded full songs."""
    from scipy import signal
    import numpy as np

    arr = mix_wav.detach().cpu().numpy()
    # Band-pass vocal presence region (180 Hz - 4200 Hz) as estimated lead vocal, residual as backing
    sos = signal.butter(4, [180.0 / (sr / 2), 4200.0 / (sr / 2)], btype="bandpass", output="sos")
    vocal_est = signal.sosfiltfilt(sos, arr).astype(np.float32)
    acc_est = (arr - vocal_est).astype(np.float32)
    return {
        "vocal": torch.from_numpy(vocal_est),
        "accompaniment": torch.from_numpy(acc_est),
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health() -> Dict[str, object]:
    ENGINE.reload_checkpoints()
    gpu_name = torch.cuda.get_device_name(ENGINE.device) if ENGINE.device.type == "cuda" else "CPU Mode"
    return {
        "status": "ok",
        "device": str(ENGINE.device),
        "hardware": gpu_name,
        "standard_checkpoint_loaded": ENGINE.std_loaded,
        "robust_checkpoint_loaded": ENGINE.rob_loaded,
    }


@app.post("/api/protect")
def run_protection(req: ProtectRequest) -> Dict[str, object]:
    t0 = time.perf_counter()
    ENGINE.reload_checkpoints()
    session_id = f"{int(time.time())}_{uuid.uuid4().hex[:6]}"
    sess_dir = RUNTIME_DIR / session_id
    sess_dir.mkdir(parents=True, exist_ok=True)

    # 1. Decode uploaded audio or synthesize selected multi-track preset
    if req.audio_b64:
        try:
            b64_payload = req.audio_b64.split(",")[-1]
            raw_bytes = base64.b64decode(b64_payload)
            in_path = sess_dir / "raw_upload.wav"
            in_path.write_bytes(raw_bytes)
            loaded_wav, _ = load_audio_mono(in_path, target_sr=ENGINE.sample_rate)
            # Cap interactive demo duration at 12 seconds for snappy spectrogram rendering
            max_samples = ENGINE.sample_rate * 12
            loaded_wav = loaded_wav[:max_samples]
            if req.input_form == "full_song":
                stems = _separate_uploaded_song(loaded_wav, sr=ENGINE.sample_rate)
                v_clean = stems["vocal"]
                acc = stems["accompaniment"]
            else:
                v_clean = loaded_wav
                acc = torch.zeros_like(v_clean)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to decode uploaded audio: {exc}") from exc
    else:
        style = req.preset_style if req.preset_style in ("pop", "rock", "ballad") else "pop"
        real_stems = _load_real_musdb_preset(style=style, sr=ENGINE.sample_rate)
        stems = real_stems if real_stems is not None else synthesize_demo_song_stems(
            duration_sec=4.096, sr=ENGINE.sample_rate, style=style, seed=2026
        )
        v_clean = stems["vocal"]
        acc = stems["accompaniment"] if req.input_form == "full_song" else torch.zeros_like(v_clean)

    # 2. Run both Standard and Robust models (for PSD comparison + active selection)
    with torch.no_grad():
        v_dev = v_clean.unsqueeze(0).to(ENGINE.device)
        acc_dev = acc.unsqueeze(0).to(ENGINE.device)

        vp_std = ENGINE.std_model(v_dev, strength=req.strength)
        vp_rob = ENGINE.rob_model(v_dev, strength=req.strength)
        v_plus = vp_rob if req.defense_mode == "robust" else vp_std

        # 3. Apply optional Real-World Channel Attack before attacker's VC model
        v_transmitted = ENGINE.channel_eval.apply(v_plus, attack_type=req.channel_attack, accompaniment=acc_dev)

        # 4. Frozen Voice Conversion Attack X(S, v) -> v' and X(S, v+) -> v-
        v_prime = ENGINE.attacker(v_dev)
        v_minus = ENGINE.attacker(v_transmitted)

        # 5. Reconstruct full song stems if requested (Paper Table 1 Row 2)
        if req.input_form == "full_song":
            out_v = (v_dev + acc_dev).clamp(-1.0, 1.0)[0].cpu()
            out_vp = (v_plus + acc_dev).clamp(-1.0, 1.0)[0].cpu()
            out_vprime = (v_prime + acc_dev).clamp(-1.0, 1.0)[0].cpu()
            out_vminus = (v_minus + acc_dev).clamp(-1.0, 1.0)[0].cpu()
        else:
            out_v = v_dev[0].cpu()
            out_vp = v_plus[0].cpu()
            out_vprime = v_prime[0].cpu()
            out_vminus = v_minus[0].cpu()

    # 6. Save audio files & diagnostic plots
    save_audio_mono(sess_dir / "v_original.wav", out_v, sr=ENGINE.sample_rate)
    save_audio_mono(sess_dir / "v_protected.wav", out_vp, sr=ENGINE.sample_rate)
    save_audio_mono(sess_dir / "v_cloned_clean.wav", out_vprime, sr=ENGINE.sample_rate)
    save_audio_mono(sess_dir / "v_cloned_broken.wav", out_vminus, sr=ENGINE.sample_rate)

    plot_quadruplet_spectrograms(
        v_dev[0].cpu(),
        v_plus[0].cpu(),
        v_prime[0].cpu(),
        v_minus[0].cpu(),
        sr=ENGINE.sample_rate,
        out_path=sess_dir / "quadruplet_spec.png",
        title_prefix=f"Mode: {req.defense_mode.upper()} | Channel: {req.channel_attack} | Strength: {req.strength:.2f}",
    )
    plot_psd_mechanism_analysis(
        v_dev[0].cpu(),
        vp_std[0].cpu(),
        vp_rob[0].cpu(),
        sr=ENGINE.sample_rate,
        out_path=sess_dir / "psd_mechanism.png",
    )

    # 7. Compute 4 Objective Metrics on vocal & output streams
    metrics = ENGINE.evaluator.evaluate_quadruplet(out_v, out_vp, out_vprime, out_vminus)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    base_url = f"/sessions/{session_id}"
    return {
        "session_id": session_id,
        "elapsed_ms": elapsed_ms,
        "defense_mode": req.defense_mode,
        "channel_attack": req.channel_attack,
        "input_form": req.input_form,
        "metrics": metrics,
        "audio_urls": {
            "v_original": f"{base_url}/v_original.wav",
            "v_protected": f"{base_url}/v_protected.wav",
            "v_cloned_clean": f"{base_url}/v_cloned_clean.wav",
            "v_cloned_broken": f"{base_url}/v_cloned_broken.wav",
        },
        "plot_urls": {
            "quadruplet_spec": f"{base_url}/quadruplet_spec.png",
            "psd_mechanism": f"{base_url}/psd_mechanism.png",
        },
    }
