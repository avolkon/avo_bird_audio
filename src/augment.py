"""Аугментации train (Техдизайн §6.2; параметры — правка Бехтерева).

Все модули применяются только в режиме model.training и только к train-батчам.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class SpecAugment(nn.Module):
    """FrequencyMasking + TimeMasking на log-mel [B, 1, F, T]."""

    def __init__(self, freq_mask_param: int = 20, time_mask_param: int = 35,
                 num_freq_masks: int = 2, num_time_masks: int = 2) -> None:
        super().__init__()
        self.fp, self.tp = freq_mask_param, time_mask_param
        self.nf, self.nt = num_freq_masks, num_time_masks

    @staticmethod
    def _mask(x: torch.Tensor, axis: int, param: int) -> torch.Tensor:
        size = x.shape[axis]
        width = int(torch.randint(0, max(param, 1) + 1, (1,)).item())
        if width == 0 or width >= size:
            return x
        start = int(torch.randint(0, size - width + 1, (1,)).item())
        sl = [slice(None)] * x.dim()
        sl[axis] = slice(start, start + width)
        x[tuple(sl)] = 0.0
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        x = x.clone()
        for b in range(x.shape[0]):
            for _ in range(self.nf):
                self._mask(x[b], -2, self.fp)
            for _ in range(self.nt):
                self._mask(x[b], -1, self.tp)
        return x


def mixup_batch(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.4,
                target: str = "linear") -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Mixup в log-mel: x = lam*x + (1-lam)*x[perm]; цели: linear (lam*y + (1-lam)*y[perm]) или max."""
    lam = float(torch.distributions.Beta(alpha, alpha).sample().item()) if alpha > 0 else 1.0
    perm = torch.randperm(x.size(0), device=x.device)
    x_mix = lam * x + (1.0 - lam) * x[perm]
    if target == "max":
        y_mix = torch.maximum(y, y[perm])
    else:
        y_mix = lam * y + (1.0 - lam) * y[perm]
    return x_mix, y_mix, lam


class RandomGain(nn.Module):
    """Случайное усиление waveform на [-db, db] дБ."""

    def __init__(self, db: float = 6.0, p: float = 0.5) -> None:
        super().__init__()
        self.db, self.p = db, p

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return wav
        b = wav.shape[0]
        apply = (torch.rand(b, 1, device=wav.device) < self.p).float()
        gain_db = (torch.rand(b, 1, device=wav.device) * 2 - 1) * self.db
        gain = 10.0 ** (gain_db / 20.0)
        return wav * (1.0 - apply + apply * gain)


class RandomTimeShift(nn.Module):
    """Циклический сдвиг waveform на случайную долю длины (<= max_frac)."""

    def __init__(self, max_frac: float = 0.5, p: float = 0.5) -> None:
        super().__init__()
        self.max_frac, self.p = max_frac, p

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return wav
        n = wav.shape[-1]
        out = wav.clone()
        for b in range(wav.shape[0]):
            if torch.rand(1).item() < self.p:
                shift = int((torch.rand(1).item() * 2 - 1) * self.max_frac * n)
                out[b] = torch.roll(wav[b], shifts=shift, dims=-1)
        return out
