"""Декодирование .ogg, нарезка и log-mel (Техдизайн §5, правки Архи и Бехтерева).

* Чтение через soundfile.SoundFile с seek — декодируется только нужное окно
  (правка Архи: без librosa.load в Dataset).
* Короткие записи дополняются циклическим повтором (np.tile, правка Бехтерева).
* Log-mel приводится к фиксированной dB-шкале [-top_db, 0] -> [0, 1];
  per-sample z-score / min-max НЕ используются (правка Бехтерева: тихие окна
  test_soundscapes не должны растягиваться до амплитуды окна с птицей).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

try:
    import soundfile as sf
except Exception:  # pragma: no cover
    sf = None


# --------------------------------------------------------------------------- #
# Аудио I/O
# --------------------------------------------------------------------------- #
def audio_info(path: str | Path) -> Tuple[int, int]:
    """(число кадров, частота дискретизации) без декодирования."""
    if sf is not None:
        try:
            info = sf.info(str(path))
            return int(info.frames), int(info.samplerate)
        except Exception:
            pass
    wav, sr = _load_full_fallback(path)
    return int(len(wav)), int(sr)


def _load_full_fallback(path: str | Path, target_sr: Optional[int] = None) -> Tuple[np.ndarray, int]:
    try:
        import torchaudio

        wav, sr = torchaudio.load(str(path))
        wav_np = wav.mean(dim=0).numpy().astype(np.float32)
    except Exception:
        import librosa

        wav_np, sr = librosa.load(str(path), sr=None, mono=True)
        wav_np = np.asarray(wav_np, dtype=np.float32)
    if target_sr is not None and sr != target_sr:
        import librosa

        wav_np = librosa.resample(wav_np, orig_sr=sr, target_sr=target_sr).astype(np.float32)
        sr = target_sr
    return wav_np, int(sr)


def read_segment(path: str | Path, start: int, n: int, sr: int = 32000) -> np.ndarray:
    """Читает n отсчётов начиная с кадра start; может вернуть меньше n (конец файла)."""
    start = max(int(start), 0)
    if sf is not None:
        try:
            with sf.SoundFile(str(path)) as f:
                if f.samplerate != sr:
                    raise RuntimeError(f"sr={f.samplerate} != {sr}")
                f.seek(min(start, len(f)))
                wav = f.read(n, dtype="float32", always_2d=True)
            return np.ascontiguousarray(wav.mean(axis=1), dtype=np.float32)
        except Exception:
            pass
    wav, _ = _load_full_fallback(path, target_sr=sr)
    return wav[start:start + n]


def load_audio(path: str | Path, sr: int = 32000) -> np.ndarray:
    """Вся запись, моно float32."""
    if sf is not None:
        try:
            wav, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
            wav = wav.mean(axis=1).astype(np.float32)
            if file_sr != sr:
                import librosa

                wav = librosa.resample(wav, orig_sr=file_sr, target_sr=sr).astype(np.float32)
            return np.ascontiguousarray(wav)
        except Exception:
            pass
    wav, _ = _load_full_fallback(path, target_sr=sr)
    return np.ascontiguousarray(wav)


# --------------------------------------------------------------------------- #
# Дополнение и кроп
# --------------------------------------------------------------------------- #
def pad_to_length(wav: np.ndarray, n: int, mode: str = "tile") -> np.ndarray:
    """Дополняет короткий фрагмент до n отсчётов: циклический повтор или нули."""
    wav = np.asarray(wav, dtype=np.float32)
    if len(wav) >= n:
        return wav[:n]
    if len(wav) == 0 or mode == "zero":
        return np.pad(wav, (0, n - len(wav))).astype(np.float32)
    reps = int(math.ceil(n / len(wav)))
    return np.tile(wav, reps)[:n].astype(np.float32)


def random_crop(wav: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if len(wav) <= n:
        return wav
    start = int(rng.integers(0, len(wav) - n + 1))
    return wav[start:start + n]


def energy_crop(wav: np.ndarray, n: int, rng: np.random.Generator, k: int = 8,
                sr: int = 32000, band: Tuple[float, float] = (1000.0, 10000.0)) -> np.ndarray:
    """Кроп с максимальной энергией в полосе 1–10 кГц среди k случайных кандидатов
    (правка Бехтерева: чистый RMS по всей полосе выбирает ветер/шум микрофона)."""
    if len(wav) <= n:
        return wav
    starts = rng.integers(0, len(wav) - n + 1, size=k)
    best, best_e = int(starts[0]), -1.0
    for s in starts:
        seg = wav[int(s):int(s) + n]
        spec = np.abs(np.fft.rfft(seg)) ** 2
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
        e = float(spec[(freqs >= band[0]) & (freqs <= band[1])].sum())
        if e > best_e:
            best, best_e = int(s), e
    return wav[best:best + n]


def slice_test(wav: np.ndarray, n_windows: int = 12, clip_samples: int = 160000,
               pad_mode: str = "tile") -> np.ndarray:
    """Минутная запись -> [n_windows, clip_samples] непересекающихся окон [0–5], …, [55–60] с."""
    total = n_windows * clip_samples
    wav = pad_to_length(np.asarray(wav, dtype=np.float32), total, pad_mode)
    return wav[:total].reshape(n_windows, clip_samples)


# --------------------------------------------------------------------------- #
# Log-mel
# --------------------------------------------------------------------------- #
class LogMelExtractor(nn.Module):
    """waveform [B, N] или [N] -> log-mel [B, 1, n_mels, T] в шкале [0, 1].

    db = 10*log10(power) (ref = 1.0, фиксированный), db = clamp(db, -top_db, 0),
    затем (db - (db_ref - top_db)) / top_db.

    Отличие от буквальной формулы ревью (db.clamp(-80, 0)): верхняя граница 0 dB
    (мощность 1.0) срезает реальные сигналы — тон амплитуды 0.1 даёт пик ≈ +10…14 dB,
    полномасштабный шум ≈ +21 dB, поэтому шкала насыщалась бы. db_ref = 40 dB —
    фиксированный опорный уровень с запасом; шкала остаётся фиксированной (не per-sample).
    """

    def __init__(self, sr: int = 32000, n_fft: int = 2048, hop_length: int = 512, n_mels: int = 128,
                 fmin: float = 50.0, fmax: float = 16000.0, top_db: float = 80.0,
                 db_ref: float = 40.0) -> None:
        super().__init__()
        self.top_db = float(top_db)
        self.db_ref = float(db_ref)
        self.sr, self.n_fft, self.hop_length, self.n_mels = sr, n_fft, hop_length, n_mels
        self.fmin, self.fmax = fmin, fmax
        self.backend = "torchaudio"
        try:
            import torchaudio

            self.mel = torchaudio.transforms.MelSpectrogram(
                sample_rate=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels,
                f_min=fmin, f_max=fmax, power=2.0, center=True, pad_mode="reflect",
                norm="slaney", mel_scale="slaney",
            )
        except Exception:  # pragma: no cover
            import librosa

            self.backend = "librosa"
            fb = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax,
                                     norm="slaney", htk=False)
            self.register_buffer("fb", torch.from_numpy(fb).float())
            self.register_buffer("window", torch.hann_window(n_fft))

    def _power_mel(self, wav: torch.Tensor) -> torch.Tensor:
        if self.backend == "torchaudio":
            return self.mel(wav)
        spec = torch.stft(wav, n_fft=self.n_fft, hop_length=self.hop_length, window=self.window,
                          center=True, pad_mode="reflect", return_complex=True)
        return torch.matmul(self.fb, spec.abs() ** 2)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        wav = wav.float()
        # Log-mel всегда в fp32: внутри autocast(fp16) мощность спектра (|STFT|^2 до ~1.7e5)
        # переполняет fp16 (max 65504) -> Inf, а 0 * Inf в mel-фильтре -> NaN
        # (падение Kaggle v1: "Input contains NaN" в evaluate после 1-й эпохи).
        with torch.autocast(device_type=wav.device.type, enabled=False):
            mel = self._power_mel(wav.float())
            db = 10.0 * torch.log10(mel.float().clamp(min=1e-10))
            db = torch.clamp(db, min=self.db_ref - self.top_db, max=self.db_ref)
            out = (db - (self.db_ref - self.top_db)) / self.top_db
        return out.unsqueeze(1).float()


def expected_frames(clip_samples: int, hop_length: int) -> int:
    return clip_samples // hop_length + 1
