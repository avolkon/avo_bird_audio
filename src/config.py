"""Конфигурация экспериментов avo_bird_audio.

Значения по умолчанию: Техдизайн v1.0 §2, §5.2, §6 + правки ревью Архи и Бехтерева
(fmin=50, фиксированная dB-шкала, num_workers=4, авто-выбор фолда).
Пути к данным можно переопределить переменными окружения
BIRD_DATA_DIR / BIRD_META_DIR / BIRD_OUT_DIR или аргументами CLI.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

KAGGLE_INPUT = "/kaggle/input/hw2-birds-sound-classification"
REPO_ROOT = Path(__file__).resolve().parents[1]


def _default_data_dir() -> str:
    env = os.environ.get("BIRD_DATA_DIR")
    if env:
        return env
    if Path(KAGGLE_INPUT).exists():
        return KAGGLE_INPUT
    return str(REPO_ROOT / "data")


def resolve_meta_dir(data_dir: str | Path, meta_dir: Optional[str | Path] = None) -> Path:
    """Каталог с train.csv / taxonomy.csv / sample_submission.csv."""
    if meta_dir:
        return Path(meta_dir)
    env = os.environ.get("BIRD_META_DIR")
    if env:
        return Path(env)
    if (Path(data_dir) / "train.csv").exists():
        return Path(data_dir)
    return REPO_ROOT / "kaggle_meta"


def _default_out_dir() -> str:
    env = os.environ.get("BIRD_OUT_DIR")
    if env:
        return env
    if Path("/kaggle/working").exists():
        return "/kaggle/working/outputs"
    return str(REPO_ROOT / "artifacts")


@dataclass
class Config:
    # --- пути ---
    data_dir: str = field(default_factory=_default_data_dir)
    meta_dir: Optional[str] = None
    out_dir: str = field(default_factory=_default_out_dir)

    # --- аудио и log-mel (Техдизайн §5.2; fmin=50 — правка Архи) ---
    sr: int = 32000
    duration_sec: float = 5.0
    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 128
    fmin: float = 50.0
    fmax: float = 16000.0
    top_db: float = 80.0
    test_windows: int = 12

    # --- разбиение (Техдизайн §4.2–4.4; авто-выбор фолда — правка Бехтерева) ---
    seed: int = 42
    n_splits: int = 5
    val_fold: Optional[int] = None  # None = выбрать фолд с минимальным n_val_only_species
    cap_per_species: Optional[int] = 100  # None = режим B (полный набор)

    # --- цели ---
    num_classes: int = 234
    secondary_weight: float = 0.0  # Exp 0–2: только primary; Exp 3: 0.5

    # --- нарезка ---
    train_crop: str = "random"  # random | energy (энергия в полосе 1–10 кГц)
    pad_mode: str = "tile"  # tile | zero

    # --- модель ---
    model: str = "baseline_cnn"  # baseline_cnn | pretrained
    backbone: str = "tf_efficientnet_b0.ns_jft_in1k"
    pretrained: bool = True
    drop_rate: float = 0.2
    use_gem: bool = False

    # --- аугментации ---
    use_augment: bool = False
    spec_augment: bool = True
    mixup: bool = True
    wave_augment: bool = True
    freq_mask_param: int = 20
    time_mask_param: int = 35
    num_freq_masks: int = 2
    num_time_masks: int = 2
    mixup_alpha: float = 0.4
    mixup_target: str = "linear"  # linear | max
    mixup_prob: float = 0.5

    # --- оптимизация ---
    batch_size: int = 64
    epochs: int = 12
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    amp: bool = True
    label_smoothing: float = 0.0

    # --- загрузка данных (правка Архи) ---
    num_workers: int = 4
    pin_memory: bool = True
    cache_in_ram: bool = False
    cache_train_crops: int = 2

    # --- прочее ---
    exp_name: str = "exp0_baseline"
    quick_test: bool = False

    @property
    def clip_samples(self) -> int:
        return int(round(self.sr * self.duration_sec))

    def resolved_meta_dir(self) -> Path:
        return resolve_meta_dir(self.data_dir, self.meta_dir)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Config":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


# Лестница экспериментов (Техдизайн §7.1)
EXPERIMENTS: Dict[str, Dict[str, Any]] = {
    "exp0_baseline": dict(model="baseline_cnn", cap_per_species=100, use_augment=False,
                          secondary_weight=0.0, lr=1e-3),
    "exp1_augs": dict(model="baseline_cnn", cap_per_species=100, use_augment=True,
                      secondary_weight=0.0, lr=1e-3),
    "exp2_pretrained": dict(model="pretrained", cap_per_species=100, use_augment=False,
                            secondary_weight=0.0, lr=1e-3),
    "exp3_combined": dict(model="pretrained", cap_per_species=None, use_augment=True,
                          secondary_weight=0.5, lr=1e-3),
}


def make_experiment_config(exp: str, **overrides: Any) -> Config:
    if exp not in EXPERIMENTS:
        raise ValueError(f"Неизвестный эксперимент {exp!r}; доступны {list(EXPERIMENTS)}")
    params: Dict[str, Any] = dict(EXPERIMENTS[exp])
    params["exp_name"] = exp
    params.update({k: v for k, v in overrides.items() if v is not None})
    return Config(**params)
