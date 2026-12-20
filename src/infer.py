"""Предсказание test_soundscapes и файл отправки (Техдизайн §5.6 + правки ревью).

python -m src.infer --ckpt outputs/exp0_baseline/best.pt [outputs/exp3_combined/best.pt ...]
                    [--weights 0.5 0.5] [--smooth-windows] [--out submission.csv]
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import Config, resolve_meta_dir
from .data import BirdTestDataset, load_sample_submission, load_taxonomy, load_train_meta, unscored_species
from .features import LogMelExtractor
from .models import build_model


def load_checkpoint(path: str | Path, device: torch.device) -> Tuple[torch.nn.Module, Config, List[str]]:
    ck = torch.load(str(path), map_location=device, weights_only=False)
    cfg = Config.from_dict(ck["config"])
    classes = list(ck["classes"])
    model = build_model(cfg.model, len(classes), cfg.backbone, pretrained=False, drop_rate=cfg.drop_rate,
                        use_gem=cfg.use_gem)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg, classes


@torch.no_grad()
def predict_test(models: Sequence[torch.nn.Module], cfg: Config, test_dir: str | Path, device: torch.device,
                 weights: Optional[Sequence[float]] = None, batch_files: int = 4) -> Tuple[List[str], np.ndarray]:
    """-> (row_ids в порядке файлов × окон, вероятности [N_files*12, C])."""
    logmel = LogMelExtractor(cfg.sr, cfg.n_fft, cfg.hop_length, cfg.n_mels, cfg.fmin, cfg.fmax, cfg.top_db).to(device)
    ds = BirdTestDataset(test_dir, cfg.test_windows, cfg.clip_samples, cfg.sr, cfg.duration_sec, cfg.pad_mode)
    dl = DataLoader(ds, batch_size=batch_files, shuffle=False, num_workers=0)
    w = np.ones(len(models)) if weights is None else np.asarray(weights, dtype=float)
    w = w / w.sum()
    row_ids: List[str] = []
    probs: List[np.ndarray] = []
    for wins, ids in dl:
        b, k, n = wins.shape
        x = logmel(wins.reshape(b * k, n).to(device))
        acc = None
        for m, wi in zip(models, w):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                p = torch.sigmoid(m(x).float())
            acc = wi * p if acc is None else acc + wi * p
        probs.append(acc.cpu().numpy())
        for i in range(b):
            row_ids.extend(list(ids[j][i] if isinstance(ids[j], (list, tuple)) else ids[j][i] for j in range(k)))
    return row_ids, np.concatenate(probs) if probs else np.zeros((0, cfg.num_classes), np.float32)


def smooth_windows(row_ids: Sequence[str], probs: np.ndarray, w_neighbor: float = 0.15,
                   duration_sec: float = 5.0, n_windows: int = 12) -> np.ndarray:
    """Сглаживание соседних окон внутри одной минутной записи (правка Бехтерева):
    внутри: 0.15*prev + 0.70*cur + 0.15*next; на краях: 0.85*cur + 0.15*neighbor."""
    out = probs.copy()
    groups: Dict[str, List[Tuple[int, int]]] = {}
    for i, rid in enumerate(row_ids):
        stem, end = rid.rsplit("_", 1)
        groups.setdefault(stem, []).append((int(round(int(end) / duration_sec)) - 1, i))
    a = w_neighbor
    for items in groups.values():
        items.sort()
        idx = [i for _, i in items]
        p = probs[idx]
        n = len(idx)
        for t in range(n):
            if n == 1:
                continue
            if t == 0:
                out[idx[t]] = (1 - a) * p[t] + a * p[t + 1]
            elif t == n - 1:
                out[idx[t]] = (1 - a) * p[t] + a * p[t - 1]
            else:
                out[idx[t]] = a * p[t - 1] + (1 - 2 * a) * p[t] + a * p[t + 1]
    return out


def build_submission(row_ids: Sequence[str], probs: np.ndarray, sample: pd.DataFrame,
                     classes: Sequence[str], unscored: Sequence[str]) -> pd.DataFrame:
    cols = list(sample.columns[1:])
    assert list(classes) == cols or set(classes) == set(cols)
    df = pd.DataFrame(np.asarray(probs, dtype=np.float64), columns=list(classes))
    df.insert(0, "row_id", list(row_ids))
    df = df.set_index("row_id")
    missing = [r for r in sample["row_id"] if r not in df.index]
    assert not missing, f"нет предсказаний для {len(missing)} row_id, напр. {missing[:3]}"
    df = df.loc[list(sample["row_id"]), cols].reset_index()
    for c in unscored:
        if c in df.columns:
            df[c] = 0.0
    validate_submission(df, sample, unscored)
    return df


def validate_submission(sub: pd.DataFrame, sample: pd.DataFrame, unscored: Sequence[str] = ()) -> None:
    assert sub.shape == sample.shape, f"shape {sub.shape} != {sample.shape}"
    assert list(sub.columns) == list(sample.columns), "порядок столбцов отличается от sample_submission"
    assert list(sub["row_id"].astype(str)) == list(sample["row_id"].astype(str)), "порядок row_id отличается"
    vals = sub.iloc[:, 1:].to_numpy(dtype=float)
    assert np.isfinite(vals).all(), "NaN/Inf в предсказаниях"
    assert vals.min() >= 0.0 and vals.max() <= 1.0, "значения вне [0, 1]"
    for c in unscored:
        assert (sub[c] == 0.0).all(), f"неоцениваемый вид {c} не обнулён"


def run(ckpts: Sequence[str], data_dir: str, meta_dir: Optional[str], out: str,
        weights: Optional[Sequence[float]] = None, smooth: bool = False) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = [load_checkpoint(c, device) for c in ckpts]
    models = [m for m, _, _ in loaded]
    cfg, classes = loaded[0][1], loaded[0][2]
    mdir = resolve_meta_dir(data_dir, meta_dir)
    sample = load_sample_submission(mdir)
    tax = load_taxonomy(mdir)
    assert tax == list(sample.columns[1:])
    unscored = unscored_species(load_train_meta(mdir), tax)
    row_ids, probs = predict_test(models, cfg, Path(data_dir) / "test_soundscapes", device, weights)
    if smooth:
        probs = smooth_windows(row_ids, probs, duration_sec=cfg.duration_sec, n_windows=cfg.test_windows)
    sub = build_submission(row_ids, probs, sample, classes, unscored)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    print(f"submission: {out} shape={sub.shape}, unscored zeroed={len(unscored)}, smooth={smooth}")
    return sub


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--weights", nargs="+", type=float)
    p.add_argument("--data-dir", default=Config().data_dir)
    p.add_argument("--meta-dir")
    p.add_argument("--out", default="submission.csv")
    p.add_argument("--smooth-windows", action="store_true")
    a = p.parse_args()
    run(a.ckpt, a.data_dir, a.meta_dir, a.out, a.weights, a.smooth_windows)


if __name__ == "__main__":
    main()
