"""Цикл обучения и CLI.

python -m src.train --exp exp0_baseline [--data-dir ...] [--out-dir ...] [--epochs N] [--cap N|none]
                    [--backbone NAME] [--secondary-weight W] [--val-fold K] [--cache] [--quick-test]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .augment import RandomGain, RandomTimeShift, SpecAugment, mixup_batch
from .config import EXPERIMENTS, Config, make_experiment_config
from .data import (BirdTrainDataset, load_train_meta, load_taxonomy, make_split, save_split)
from .features import LogMelExtractor
from .metrics import macro_roc_auc
from .models import build_model, count_parameters


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_logmel(cfg: Config) -> LogMelExtractor:
    return LogMelExtractor(cfg.sr, cfg.n_fft, cfg.hop_length, cfg.n_mels, cfg.fmin, cfg.fmax, cfg.top_db)


def loader_kwargs(cfg: Config) -> Dict:
    nw = cfg.num_workers
    kw = dict(num_workers=nw, pin_memory=cfg.pin_memory and torch.cuda.is_available(),
              worker_init_fn=_worker_init)
    if nw > 0:
        kw["persistent_workers"] = True
    return kw


def prepare_data(cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame, Dict, List[str], pd.DataFrame]:
    meta_dir = cfg.resolved_meta_dir()
    classes = load_taxonomy(meta_dir)
    full = load_train_meta(meta_dir)
    train_df, val_df, report = make_split(full, cap=cfg.cap_per_species, n_splits=cfg.n_splits,
                                          seed=cfg.seed, val_fold=cfg.val_fold)
    return train_df, val_df, report, classes, full


@torch.no_grad()
def evaluate(model: nn.Module, logmel: LogMelExtractor, loader: DataLoader, device: torch.device,
             classes: List[str], amp: bool) -> Tuple[float, int, Dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    preds, ys = [], []
    for wav, _, y_primary in loader:
        wav = wav.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(logmel(wav))
        preds.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(y_primary.numpy())
    p, y = np.concatenate(preds), np.concatenate(ys)
    score, n, per_class = macro_roc_auc(y, p, classes)
    return score, n, per_class, y, p


def fit(cfg: Config) -> Dict:
    seed_everything(cfg.seed)
    device = get_device()
    out = Path(cfg.out_dir) / cfg.exp_name
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "config.json")

    train_df, val_df, report, classes, full = prepare_data(cfg)
    if cfg.quick_test:
        train_df = train_df.groupby("primary_label", sort=True).head(2).head(64).reset_index(drop=True)
        val_df = val_df.head(64).reset_index(drop=True)
        cfg.epochs = min(cfg.epochs, 1)
        cfg.num_workers = 0
    save_split(train_df, val_df, report, out)
    print(f"[{cfg.exp_name}] regime={report['regime']} train={len(train_df)} val={len(val_df)} "
          f"val_fold={report['val_fold']} n_scored_val_species={report['n_scored_val_species']} "
          f"n_val_only_species={report['n_val_only_species']} device={device}")

    audio_dir = Path(cfg.data_dir) / "train_audio"
    ds_tr = BirdTrainDataset(train_df, audio_dir, classes, train=True, clip_samples=cfg.clip_samples,
                             sr=cfg.sr, secondary_weight=cfg.secondary_weight, crop=cfg.train_crop,
                             pad_mode=cfg.pad_mode, seed=cfg.seed, cache_in_ram=cfg.cache_in_ram,
                             cache_train_crops=cfg.cache_train_crops)
    ds_va = BirdTrainDataset(val_df, audio_dir, classes, train=False, clip_samples=cfg.clip_samples,
                             sr=cfg.sr, pad_mode=cfg.pad_mode, seed=cfg.seed, cache_in_ram=cfg.cache_in_ram)
    g = torch.Generator().manual_seed(cfg.seed)
    dl_tr = DataLoader(ds_tr, batch_size=cfg.batch_size, shuffle=True, drop_last=len(ds_tr) > cfg.batch_size,
                       generator=g, **loader_kwargs(cfg))
    dl_va = DataLoader(ds_va, batch_size=cfg.batch_size * 2, shuffle=False, **loader_kwargs(cfg))

    logmel = make_logmel(cfg).to(device)
    model = build_model(cfg.model, len(classes), cfg.backbone, cfg.pretrained, cfg.drop_rate, cfg.use_gem).to(device)
    n_params = count_parameters(model)
    spec = SpecAugment(cfg.freq_mask_param, cfg.time_mask_param, cfg.num_freq_masks, cfg.num_time_masks).to(device)
    gain, shift = RandomGain().to(device), RandomTimeShift().to(device)
    aug_on = cfg.use_augment

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: List[Dict] = []
    best = -1.0
    best_path = out / "best.pt"
    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        if aug_on and cfg.wave_augment:
            gain.train(); shift.train()
        spec.train()
        te = time.time()
        losses = []
        for wav, y, _ in dl_tr:
            wav = wav.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if aug_on and cfg.wave_augment:
                wav = shift(gain(wav))
            x = logmel(wav)
            if aug_on and cfg.spec_augment:
                x = spec(x)
            if aug_on and cfg.mixup and torch.rand(1).item() < cfg.mixup_prob:
                x, y, _ = mixup_batch(x, y, cfg.mixup_alpha, cfg.mixup_target)
            if cfg.label_smoothing > 0:
                y = y * (1 - cfg.label_smoothing) + 0.5 * cfg.label_smoothing
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits.float(), y)
            scaler.scale(loss).backward()
            if cfg.grad_clip:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.item()))
        scheduler.step()
        val_auc, n_scored, per_class, yv, pv = evaluate(model, logmel, dl_va, device, classes, use_amp)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)) if losses else float("nan"),
               "val_macro_roc_auc": val_auc, "n_scored_val_species": n_scored,
               "lr": optimizer.param_groups[0]["lr"], "epoch_sec": time.time() - te}
        history.append(row)
        print(f"  epoch {epoch:02d} loss={row['train_loss']:.4f} val_macro_auc={val_auc:.4f} "
              f"(n_scored={n_scored}) {row['epoch_sec']:.0f}s")
        if np.isfinite(val_auc) and val_auc > best or not best_path.exists():
            best = val_auc if np.isfinite(val_auc) else best
            torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "classes": classes,
                        "epoch": epoch, "val_macro_roc_auc": val_auc}, best_path)
            pd.DataFrame({"species": list(per_class), "roc_auc": list(per_class.values())}).to_csv(
                out / "val_per_class_best.csv", index=False)
            np.save(out / "val_pred_best.npy", pv)
            np.save(out / "val_true.npy", yv)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)

    train_time = time.time() - t0
    summary = {
        "exp": cfg.exp_name, "model": cfg.model if cfg.model == "baseline_cnn" else cfg.backbone,
        "regime": report["regime"], "n_train": len(train_df), "n_val": len(val_df),
        "augmentations": ("SpecAugment+Mixup+Gain+TimeShift" if aug_on else "нет"),
        "secondary_weight": cfg.secondary_weight, "epochs": cfg.epochs, "seed": cfg.seed,
        "n_params": n_params, "train_time_sec": train_time,
        "best_val_macro_roc_auc": best, "best_epoch": int(max(history, key=lambda r: (r["val_macro_roc_auc"] if np.isfinite(r["val_macro_roc_auc"]) else -1))["epoch"]),
        "checkpoint": str(best_path),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def _cap(v: str) -> Optional[int]:
    return None if str(v).lower() in ("none", "0", "full") else int(v)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Обучение модели классификации звуков птиц")
    p.add_argument("--exp", default="exp0_baseline", choices=list(EXPERIMENTS))
    p.add_argument("--data-dir")
    p.add_argument("--meta-dir")
    p.add_argument("--out-dir")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--cap", type=_cap, help="<=N записей на вид; 'none' = полный набор")
    p.add_argument("--backbone")
    p.add_argument("--secondary-weight", type=float)
    p.add_argument("--val-fold", type=int)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--label-smoothing", type=float)
    p.add_argument("--cache", action="store_true", default=None)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--exp-name", help="имя каталога прогона (по умолчанию = --exp)")
    p.add_argument("--quick-test", action="store_true")
    return p


def config_from_args(a: argparse.Namespace) -> Config:
    over = dict(data_dir=a.data_dir, meta_dir=a.meta_dir, out_dir=a.out_dir, epochs=a.epochs,
                batch_size=a.batch_size, lr=a.lr, backbone=a.backbone,
                secondary_weight=a.secondary_weight, val_fold=a.val_fold, num_workers=a.num_workers,
                seed=a.seed, label_smoothing=a.label_smoothing)
    if a.cap is not None or "--cap" in sys.argv:
        over["cap_per_species"] = a.cap if a.cap is not None else None
    cfg = make_experiment_config(a.exp, **over)
    if "--cap" in sys.argv and a.cap is None:
        cfg.cap_per_species = None
    if a.cache:
        cfg.cache_in_ram = True
    if a.no_pretrained:
        cfg.pretrained = False
    if a.exp_name:
        cfg.exp_name = a.exp_name
    cfg.quick_test = a.quick_test
    return cfg


def main() -> None:
    cfg = config_from_args(build_parser().parse_args())
    fit(cfg)


if __name__ == "__main__":
    main()
