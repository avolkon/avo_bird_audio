"""Метаданные, разбиение по авторам, цели и Dataset'ы (Техдизайн §4–5 + правки ревью).

Порядок (Техдизайн §4.4): нормализация author -> StratifiedGroupKFold на ПОЛНОМ train.csv
(уровень записей, до нарезки) -> Unknown в train -> урезание <= cap только внутри train.
Поэтому validation одинакова для режима A (<=100 на вид) и режима B (полный набор).
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

from .features import audio_info, load_audio, pad_to_length, read_segment, slice_test

UNKNOWN = "unknown"


# --------------------------------------------------------------------------- #
# Метаданные
# --------------------------------------------------------------------------- #
def normalize_author(s: object) -> str:
    """author_norm = схлопнуть пробелы (включая внутренние) + нижний регистр (правка Бехтерева)."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return UNKNOWN
    return " ".join(str(s).split()).lower()


def load_taxonomy(meta_dir: str | Path) -> List[str]:
    tax = pd.read_csv(Path(meta_dir) / "taxonomy.csv", dtype={"primary_label": str})
    return tax["primary_label"].astype(str).tolist()


def load_sample_submission(meta_dir: str | Path) -> pd.DataFrame:
    return pd.read_csv(Path(meta_dir) / "sample_submission.csv", dtype={"row_id": str})


def load_train_meta(meta_dir: str | Path) -> pd.DataFrame:
    df = pd.read_csv(Path(meta_dir) / "train.csv", dtype={"primary_label": str})
    df["primary_label"] = df["primary_label"].astype(str)
    df["author_norm"] = df["author"].map(normalize_author)
    return df


def parse_secondary_labels(s: object) -> List[str]:
    """Разбор строки вида "['abc', 'def']" или "[]"."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return []
    if isinstance(s, (list, tuple)):
        return [str(x) for x in s]
    text = str(s).strip()
    if text in ("", "[]", "nan"):
        return []
    try:
        val = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        val = [t.strip().strip("'\"") for t in text.strip("[]").split(",") if t.strip()]
    if isinstance(val, (str,)):
        return [val]
    return [str(x) for x in val]


def build_targets(df: pd.DataFrame, classes: Sequence[str], secondary_weight: float = 0.0) -> np.ndarray:
    """Мультилейбл-цели [N, C]: primary = 1.0, secondary = secondary_weight (если > 0)."""
    idx = {c: i for i, c in enumerate(classes)}
    y = np.zeros((len(df), len(classes)), dtype=np.float32)
    prim = df["primary_label"].astype(str).tolist()
    for r, p in enumerate(prim):
        if p in idx:
            y[r, idx[p]] = 1.0
    if secondary_weight > 0 and "secondary_labels" in df.columns:
        for r, s in enumerate(df["secondary_labels"].tolist()):
            for lab in parse_secondary_labels(s):
                j = idx.get(lab)
                if j is not None and y[r, j] < secondary_weight:
                    y[r, j] = float(secondary_weight)
    return y


# --------------------------------------------------------------------------- #
# Разбиение
# --------------------------------------------------------------------------- #
def make_folds(df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> Tuple[np.ndarray, List[Dict]]:
    """Назначает каждой записи номер фолда. Unknown -> -1 (всегда train)."""
    fold_of = np.full(len(df), -1, dtype=int)
    known = (df["author_norm"] != UNKNOWN).to_numpy()
    sub = df.loc[known]
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    known_pos = np.flatnonzero(known)
    stats: List[Dict] = []
    for k, (_, val_idx) in enumerate(sgkf.split(sub, sub["primary_label"], groups=sub["author_norm"])):
        fold_of[known_pos[val_idx]] = k
    for k in range(n_splits):
        val = df[fold_of == k]
        tr = df[fold_of != k]
        val_sp, tr_sp = set(val["primary_label"]), set(tr["primary_label"])
        stats.append({
            "fold": k,
            "n_val": int(len(val)),
            "n_train": int(len(tr)),
            "n_val_species": int(len(val_sp)),
            "n_val_only_species": int(len(val_sp - tr_sp)),
            "val_only_species": sorted(val_sp - tr_sp),
            "n_scored_val_species": int(len(val_sp)),  # primary-only y_val: вид оценивается, если есть в val
        })
    return fold_of, stats


def choose_fold(stats: List[Dict], val_fold: Optional[int] = None) -> int:
    if val_fold is not None:
        return int(val_fold)
    return int(min(stats, key=lambda s: (s["n_val_only_species"], s["fold"]))["fold"])


def cap_per_species(df: pd.DataFrame, n: Optional[int], seed: int = 42) -> pd.DataFrame:
    """Не более n записей на primary_label, отбор с фиксированным seed внутри вида."""
    if n is None or n <= 0:
        return df.reset_index(drop=True)
    parts = [g.sample(n=min(len(g), n), random_state=seed) for _, g in df.groupby("primary_label", sort=True)]
    out = pd.concat(parts).sort_index()
    return out.reset_index(drop=True)


def make_split(df: pd.DataFrame, cap: Optional[int] = 100, n_splits: int = 5, seed: int = 42,
               val_fold: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Полный split: (train_df, val_df, отчёт). df — полный train.csv с author_norm."""
    df = df.reset_index(drop=True)
    fold_of, stats = make_folds(df, n_splits=n_splits, seed=seed)
    k = choose_fold(stats, val_fold)
    val_df = df[fold_of == k].reset_index(drop=True)
    train_full = df[fold_of != k].reset_index(drop=True)

    # Обязательные проверки (Техдизайн §4.3)
    assert set(train_full["author_norm"]) & set(val_df["author_norm"]) == set(), "утечка по author"
    assert set(train_full["filename"]) & set(val_df["filename"]) == set(), "утечка по filename"
    assert len(train_full) + len(val_df) == len(df), "разбиение не покрывает train.csv"
    assert (val_df["author_norm"] != UNKNOWN).all(), "Unknown попал в validation"

    train_df = cap_per_species(train_full, cap, seed=seed)
    assert set(train_df["filename"]) <= set(train_full["filename"])
    assert set(train_df["author_norm"]) & set(val_df["author_norm"]) == set()

    chosen = stats[k]
    report = {
        "seed": seed,
        "n_splits": n_splits,
        "val_fold": k,
        "val_fold_mode": "auto(min n_val_only_species)" if val_fold is None else "fixed",
        "folds": stats,
        "n_total": int(len(df)),
        "n_unknown": int((df["author_norm"] == UNKNOWN).sum()),
        "n_authors_norm": int(df["author_norm"].nunique()),
        "n_train_before_cap": int(len(train_full)),
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "cap_per_species": cap,
        "regime": "B_full" if not cap else f"A_cap{cap}",
        "n_train_species": int(train_df["primary_label"].nunique()),
        "n_val_species": chosen["n_val_species"],
        "n_scored_val_species": chosen["n_scored_val_species"],
        "n_val_only_species": chosen["n_val_only_species"],
        "val_only_species": chosen["val_only_species"],
        "val_species_without_positives_note": "виды без позитивов в val пропускаются метрикой",
    }
    return train_df, val_df, report


def save_split(train_df: pd.DataFrame, val_df: pd.DataFrame, report: Dict, out_dir: str | Path,
               tag: str = "") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["filename", "author_norm", "primary_label"]
    a = train_df[cols].assign(part="train", regime=report["regime"])
    b = val_df[cols].assign(part="val", regime=report["regime"])
    path = out / f"split{tag}.csv"
    pd.concat([a, b]).to_csv(path, index=False)
    (out / f"split_report{tag}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Dataset'ы
# --------------------------------------------------------------------------- #
class BirdTrainDataset(Dataset):
    """Запись train_audio -> (waveform [clip_samples], target [C], y_primary [C]).

    train=True: случайный (или энергетический) 5-с кроп, читается только окно (seek+read).
    train=False (validation): фиксированные первые 5 с (правка Бехтерева).
    Короткие записи дополняются циклическим повтором (pad_mode='tile').

    cache_in_ram=True: для train заранее считаются cache_train_crops случайных окон на запись
    и хранятся как float32 waveform; на каждой эпохе берётся одно из них (или другое из кэша).
    Для validation кэшируется одно фиксированное окно.
    """

    def __init__(self, df: pd.DataFrame, audio_dir: str | Path, classes: Sequence[str],
                 train: bool, clip_samples: int = 160000, sr: int = 32000,
                 secondary_weight: float = 0.0, crop: str = "random", pad_mode: str = "tile",
                 seed: int = 42, cache_in_ram: bool = False, cache_train_crops: int = 2) -> None:
        self.df = df.reset_index(drop=True)
        self.audio_dir = Path(audio_dir)
        self.paths = [self.audio_dir / f for f in self.df["filename"].astype(str)]
        self.train = train
        self.clip = int(clip_samples)
        self.sr = sr
        self.crop = crop
        self.pad_mode = pad_mode
        self.seed = seed
        self.classes = list(classes)
        # Цели обучения могут включать мягкие secondary; цели оценки всегда primary-only.
        self.targets = build_targets(self.df, classes, secondary_weight if train else 0.0)
        self.primary = build_targets(self.df, classes, 0.0)
        self._frames: Optional[np.ndarray] = None
        self.cache: Optional[np.ndarray] = None
        self.n_cached = cache_train_crops if train else 1
        if cache_in_ram:
            self.build_cache()

    def __len__(self) -> int:
        return len(self.df)

    def frames(self) -> np.ndarray:
        if self._frames is None:
            self._frames = np.array([audio_info(p)[0] for p in self.paths], dtype=np.int64)
        return self._frames

    def _rng(self, i: int, salt: int = 0) -> np.random.Generator:
        if self.train:
            return np.random.default_rng()  # DataLoader сам сидирует воркеры
        return np.random.default_rng(self.seed + 1000003 * i + salt)

    def _read_clip(self, i: int, rng: np.random.Generator, fixed_first: bool) -> np.ndarray:
        path = self.paths[i]
        n_frames = int(self.frames()[i])
        if n_frames <= self.clip:
            wav = read_segment(path, 0, self.clip, self.sr)
            return pad_to_length(wav, self.clip, self.pad_mode)
        if fixed_first:
            start = 0
        elif self.crop == "energy":
            from .features import energy_crop

            wav = load_audio(path, self.sr)
            return pad_to_length(energy_crop(wav, self.clip, rng, sr=self.sr), self.clip, self.pad_mode)
        else:
            start = int(rng.integers(0, n_frames - self.clip + 1))
        wav = read_segment(path, start, self.clip, self.sr)
        return pad_to_length(wav, self.clip, self.pad_mode)

    def build_cache(self) -> None:
        n = len(self)
        self.cache = np.zeros((n, self.n_cached, self.clip), dtype=np.float32)
        for i in range(n):
            for c in range(self.n_cached):
                rng = np.random.default_rng(self.seed + 7919 * i + c)
                self.cache[i, c] = self._read_clip(i, rng, fixed_first=not self.train)

    def __getitem__(self, i: int):
        if self.cache is not None:
            c = int(np.random.randint(self.n_cached)) if (self.train and self.n_cached > 1) else 0
            wav = self.cache[i, c]
        else:
            wav = self._read_clip(i, self._rng(i), fixed_first=not self.train)
        return (torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)),
                torch.from_numpy(self.targets[i]),
                torch.from_numpy(self.primary[i]))


def test_row_ids(stem: str, n_windows: int = 12, duration_sec: float = 5.0) -> List[str]:
    """row_id = <имя записи>_<конец окна в секундах>: _5, _10, …, _60."""
    return [f"{stem}_{int(round((w + 1) * duration_sec))}" for w in range(n_windows)]


class BirdTestDataset(Dataset):
    """test_soundscapes/*.ogg -> (windows [12, clip_samples], row_ids[12])."""

    def __init__(self, test_dir: str | Path, n_windows: int = 12, clip_samples: int = 160000,
                 sr: int = 32000, duration_sec: float = 5.0, pad_mode: str = "tile",
                 files: Optional[Sequence[str | Path]] = None) -> None:
        self.test_dir = Path(test_dir)
        self.files = [Path(f) for f in files] if files is not None else sorted(self.test_dir.glob("*.ogg"))
        self.n_windows = n_windows
        self.clip = clip_samples
        self.sr = sr
        self.duration_sec = duration_sec
        self.pad_mode = pad_mode

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        path = self.files[i]
        wav = load_audio(path, self.sr)
        wins = slice_test(wav, self.n_windows, self.clip, self.pad_mode)
        return torch.from_numpy(np.ascontiguousarray(wins)), test_row_ids(path.stem, self.n_windows, self.duration_sec)


def unscored_species(train_df_full: pd.DataFrame, classes: Sequence[str]) -> List[str]:
    """Виды из taxonomy без обучающих записей (28 по EDA)."""
    present = set(train_df_full["primary_label"].astype(str))
    return [c for c in classes if c not in present]
