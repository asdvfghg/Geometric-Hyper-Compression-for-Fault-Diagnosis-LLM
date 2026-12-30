"""Shared vibration encoder with fault, state, and severity-risk heads."""

from __future__ import annotations

import os

import torch
from torch import nn

from models.FCN import FeatureEncoder


STATE_SEVERITY = [0, 1, 2, 3, 1, 2, 3, 1, 2, 3]
STATE_LOCATION = [0, 1, 1, 1, 2, 2, 2, 3, 3, 3]


def risk_target_from_state(label_ids: torch.Tensor) -> torch.Tensor:
    mapping = torch.tensor(STATE_SEVERITY, dtype=torch.long, device=label_ids.device)
    return mapping[label_ids]


def location_target_from_state(label_ids: torch.Tensor) -> torch.Tensor:
    mapping = torch.tensor(STATE_LOCATION, dtype=torch.long, device=label_ids.device)
    return mapping[label_ids]


def _analytic_envelope(x: torch.Tensor) -> torch.Tensor:
    """Return the analytic-signal envelope without SciPy."""
    length = x.shape[-1]
    spectrum = torch.fft.fft(x, dim=-1)
    multiplier = torch.zeros(length, device=x.device, dtype=x.dtype)
    multiplier[0] = 1
    if length % 2 == 0:
        multiplier[1 : length // 2] = 2
        multiplier[length // 2] = 1
    else:
        multiplier[1 : (length + 1) // 2] = 2
    return torch.abs(torch.fft.ifft(spectrum * multiplier, dim=-1))


class SpectrumEncoder(nn.Module):
    """Encode envelope-spectrum and log-STFT tensors to the FCN latent width."""

    def __init__(self, output_length: int = 47):
        super().__init__()
        self.output_length = output_length
        self.envelope_encoder = nn.Sequential(
            nn.Conv1d(3, 32, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=7, stride=4, padding=3),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(output_length),
        )
        self.stft_encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, output_length)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x[:, :1] - x[:, 1:2]
        stacked = torch.cat([x, residual], dim=1)

        envelope = _analytic_envelope(stacked)
        envelope = torch.log1p(torch.abs(torch.fft.rfft(envelope, dim=-1)))

        # Use a fixed 256-point window so STFT memory is independent of input length.
        stft = torch.stft(
            stacked.reshape(-1, stacked.shape[-1]),
            n_fft=256,
            hop_length=64,
            window=torch.hann_window(256, device=stacked.device, dtype=stacked.dtype),
            return_complex=True,
        )
        stft = torch.log1p(torch.abs(stft))
        stft = stft.reshape(
            stacked.shape[0], stacked.shape[1], stft.shape[-2], stft.shape[-1]
        )

        envelope_feature = self.envelope_encoder(envelope)
        stft_feature = self.stft_encoder(stft).squeeze(-2)
        return 0.5 * (envelope_feature + stft_feature)


class MultiTaskFaultNetwork(nn.Module):
    """One vibration representation routed to three independent task heads."""

    def __init__(self, use_transforms: bool = True, dropout: float = 0.1):
        super().__init__()
        self.use_transforms = bool(use_transforms)
        self.time_encoder = FeatureEncoder()
        self.spectrum_encoder = SpectrumEncoder() if use_transforms else None
        self.fusion = (
            nn.Sequential(
                nn.Conv1d(256, 128, kernel_size=1),
                nn.BatchNorm1d(128),
                nn.GELU(),
            )
            if use_transforms
            else nn.Identity()
        )
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 47, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fault_head = nn.Linear(256, 2)
        self.location_head = nn.Linear(256, 4)
        self.severe_location_head = nn.Linear(256, 2)
        self.state_head = nn.Linear(256, 10)
        self.risk_head = nn.Linear(256, 4)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        time_feature = self.time_encoder(x)
        if self.use_transforms:
            spectrum_feature = self.spectrum_encoder(x)
            feature = self.fusion(torch.cat([time_feature, spectrum_feature], dim=1))
        else:
            feature = time_feature
        shared = self.shared(feature)
        return {
            "fault": self.fault_head(shared),
            "location": self.location_head(shared),
            "severe_location": self.severe_location_head(shared),
            "state": self.state_head(shared),
            "risk": self.risk_head(shared),
        }

    def save_weights(self, weights_dir: str) -> None:
        os.makedirs(weights_dir, exist_ok=True)
        torch.save(
            {
                "state_dict": self.state_dict(),
                "use_transforms": self.use_transforms,
            },
            os.path.join(weights_dir, "multitask.pth"),
        )

    def load_weights(self, weights_dir: str) -> None:
        payload = torch.load(
            os.path.join(weights_dir, "multitask.pth"), map_location="cpu"
        )
        self.load_state_dict(payload["state_dict"])
