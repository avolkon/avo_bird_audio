"""Тесты пайплайна avo_bird_audio. Запуск: pytest -q tests/"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.augment import RandomGain, RandomTimeShift, SpecAugment, mixup_batch  # noqa: E402
from src.config import Config, make_experiment_config  # noqa: E402
from src.data import (BirdTestDataset, BirdTrainDataset, build_targets, load_sample_submission,  # noqa: E402
                      load_taxonomy, load_train_meta, make_split, normalize_author, parse_secondary_labels,
                      test_row_ids as make_row_ids, unscored_species)
from src.features import LogMelExtractor, pad_to_length, slice_test  # noqa: E402
from src.infer import build_submission, predict_test, smooth_windows, validate_submission  # noqa: E402
from src.metrics import macro_roc_auc  # noqa: E402
from src.models import BaselineCNN, PretrainedAudioModel  # noqa: E402

META = ROOT / "kaggle_meta"
SR = 32000
CLIP = 160000
pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


@pytest.fixture(scope="module")
def meta():
    full = load_train_meta(META)
    classes = load_taxonomy(META)
    return full, classes


# ---------------------------------------------------------------- split
def test_normalize_author():
    assert normalize_author("  John   Doe ") == "john doe"
    assert normalize_author("Unknown") == "unknown"
    assert normalize_author(np.nan) == "unknown"


def test_split_real_meta(meta):
    full, classes = meta
    assert len(full) == 35549 and len(classes) == 234
    tr_a, va_a, rep_a = make_split(full, cap=100)
    tr_b, va_b, rep_b = make_split(full, cap=None)
    for tr, va in ((tr_a, va_a), (tr_b, va_b)):
        assert set(tr.author_norm) & set(va.author_norm) == set()
        assert set(tr.filename) & set(va.filename) == set()
        assert "unknown" not in set(va.author_norm)
    assert (full.author_norm == "unknown").sum() == 1253
    # все Unknown — в train до урезания (после cap часть train-записей отбрасывается)
    unk = set(full.loc[full.author_norm == "unknown", "filename"])
    assert not (unk & set(va_a.filename)) and unk <= set(tr_b.filename)
    # validation идентична в режимах A и B
    assert list(va_a.filename) == list(va_b.filename)
    assert len(tr_b) == len(full) - len(va_b)
    assert len(tr_a) < len(tr_b)
    assert tr_a.groupby("primary_label").size().max() <= 100
    # режим A сохраняет все 206 видов
    assert tr_a.primary_label.nunique() == 206
    # авто-выбор фолда: минимальный n_val_only_species
    assert rep_a["val_fold_mode"].startswith("auto")
    assert rep_a["n_val_only_species"] == min(f["n_val_only_species"] for f in rep_a["folds"])
    assert len(rep_a["folds"]) == 5
    # фиксированный фолд
    _, va2, rep2 = make_split(full, cap=100, val_fold=2)
    assert rep2["val_fold"] == 2 and rep2["n_val_only_species"] == 2


def test_targets(meta):
    full, classes = meta
    assert parse_secondary_labels("['abc', 'def']") == ["abc", "def"]
    assert parse_secondary_labels("[]") == []
    y0 = build_targets(full, classes, 0.0)
    y5 = build_targets(full, classes, 0.5)
    assert y0.shape == (35549, 234) and y0.dtype == np.float32
    assert set(np.unique(y0)) == {0.0, 1.0}
    assert (y0.sum(1) == 1).all()
    assert (y5 == 0.5).sum() > 0
    assert ((y5 == 1.0) == (y0 == 1.0)).all()
    unsc = unscored_species(full, classes)
    assert len(unsc) == 28
    assert (y5[:, [classes.index(c) for c in unsc]] == 0).all()


# ---------------------------------------------------------------- metric
def test_macro_roc_auc():
    y = np.array([[1, 0, 1], [0, 0, 1], [1, 0, 0], [0, 0, 0]])
    p = np.array([[0.9, 0.1, 0.2], [0.2, 0.3, 0.1], [0.8, 0.2, 0.3], [0.1, 0.4, 0.4]])
    score, n, per = macro_roc_auc(y, p, ["a", "b", "c"])
    assert n == 2 and "b" not in per  # b без позитивов пропущен
    assert per["a"] == pytest.approx(1.0)
    # c: позитивы в строках 0,1; порядок c = [0.2, 0.1, 0.3, 0.4] -> AUC 0
    assert per["c"] == pytest.approx(0.0)
    assert score == pytest.approx(0.5)
    # столбец из одних единиц тоже пропускается
    y2 = np.array([[1], [1]])
    assert macro_roc_auc(y2, np.array([[0.1], [0.2]]))[1] == 0


# ---------------------------------------------------------------- features / augment
def test_logmel_fixed_db_scale():
    lm = LogMelExtractor()
    t = np.arange(CLIP) / SR
    loud = torch.tensor(0.5 * np.sin(2 * np.pi * 4000 * t), dtype=torch.float32)
    quiet = loud * 0.01
    x = lm(torch.stack([loud, quiet, torch.zeros(CLIP)]))
    assert x.shape == (3, 1, 128, 313) and x.dtype == torch.float32
    assert torch.isfinite(x).all() and x.min() >= 0 and x.max() <= 1
    assert x[2].max() == 0.0  # тишина -> 0, без NaN
    assert x[0].max() > x[1].max() + 0.1  # громкость сохраняется (нет per-sample нормировки)
    assert x[0].max() < 0.999  # нет насыщения на громком тоне


def test_pad_and_slice():
    short = np.arange(1000, dtype=np.float32)
    tiled = pad_to_length(short, 2500, "tile")
    assert len(tiled) == 2500 and tiled[1000] == 0 and tiled[2000] == 0 and tiled[1001] == 1
    assert pad_to_length(short, 2500, "zero")[1500] == 0
    wav = np.arange(12 * CLIP, dtype=np.float32)
    w = slice_test(wav)
    assert w.shape == (12, CLIP) and w[3, 0] == 3 * CLIP
    assert make_row_ids("rec")[0] == "rec_5" and make_row_ids("rec")[-1] == "rec_60"


def test_augmentations():
    torch.manual_seed(0)
    x = torch.rand(4, 1, 128, 313)
    sa = SpecAugment()
    assert (sa.fp, sa.tp, sa.nf, sa.nt) == (20, 35, 2, 2)
    sa.train()
    out = sa(x)
    assert out.shape == x.shape and (out == 0).sum() > 0 and (x == 0).sum() == 0
    sa.eval()
    assert torch.equal(sa(x), x)
    y = torch.zeros(4, 234)
    y[torch.arange(4), torch.arange(4)] = 1
    xm, ym, lam = mixup_batch(x, y, 0.4)
    assert xm.shape == x.shape and ym.shape == y.shape and 0 <= lam <= 1
    assert torch.allclose(ym.sum(1), torch.ones(4), atol=1e-5)
    _, ym2, _ = mixup_batch(x, y, 0.4, target="max")
    assert set(np.unique(ym2.numpy())) <= {0.0, 1.0}
    wav = torch.randn(3, CLIP)
    for m in (RandomGain(), RandomTimeShift()):
        m.train()
        assert m(wav).shape == wav.shape
        m.eval()
        assert torch.equal(m(wav), wav)


def test_models_forward_backward():
    x = torch.rand(2, 1, 128, 313)
    m = BaselineCNN()
    y = m(x)
    assert y.shape == (2, 234)
    assert m.head.bias[0].item() == pytest.approx(-math.log(233))
    y.sum().backward()
    assert m.head.weight.grad is not None
    p = PretrainedAudioModel(pretrained=False)
    y = p(x)
    assert y.shape == (2, 234)
    assert p.head.bias[0].item() == pytest.approx(-math.log(233))
    y.sum().backward()
    g = PretrainedAudioModel(pretrained=False, use_gem=True)
    assert g(x).shape == (2, 234)


# ---------------------------------------------------------------- audio datasets + inference
def _write_ogg(path: Path, seconds: float, freq: float, sr: int = SR) -> None:
    t = np.arange(int(seconds * sr)) / sr
    sf.write(str(path), (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32), sr, format="OGG", subtype="VORBIS")


@pytest.fixture(scope="module")
def fake_data(tmp_path_factory, meta):
    full, classes = meta
    root = tmp_path_factory.mktemp("bird")
    sample = load_sample_submission(META)
    test_dir = root / "test_soundscapes"
    test_dir.mkdir()
    stems = sorted({r.rsplit("_", 1)[0] for r in sample.row_id})
    assert len(stems) == 66
    for i, s in enumerate(stems):
        _write_ogg(test_dir / f"{s}.ogg", 60.0 if i else 57.0, 2000 + 50 * (i % 20))
    (root / "train_audio").mkdir()
    return root, sample, stems


def test_train_dataset_crops(tmp_path, meta):
    full, classes = meta
    d = tmp_path / "train_audio"
    (d / "a").mkdir(parents=True)
    _write_ogg(d / "a" / "short.ogg", 2.0, 3000)
    _write_ogg(d / "a" / "long.ogg", 12.0, 5000)
    df = pd.DataFrame({"filename": ["a/short.ogg", "a/long.ogg"], "primary_label": [classes[0], classes[1]],
                       "secondary_labels": ["[]", f"['{'23158'}']"]})
    ds_tr = BirdTrainDataset(df, d, classes, train=True, secondary_weight=0.5)
    w, y, yp = ds_tr[1]
    assert (ds_tr[0][0] != 0).float().mean() > 0.99  # короткий клип дополнен повтором
    assert w.shape == (CLIP,) and w.dtype == torch.float32
    assert y[classes.index('23158')] == 0.5 and yp[classes.index('23158')] == 0
    ds_va = BirdTrainDataset(df, d, classes, train=False, secondary_weight=0.5)
    w1, y1, _ = ds_va[1]
    w2, _, _ = ds_va[1]
    assert torch.equal(w1, w2)  # фиксированный кроп
    first = sf.read(str(d / "a" / "long.ogg"), dtype="float32")[0][:CLIP]
    assert np.allclose(w1.numpy(), first, atol=1e-4)  # первые 5 с
    assert y1[classes.index('23158')] == 0  # y_val только primary
    ds_c = BirdTrainDataset(df, d, classes, train=True, cache_in_ram=True, cache_train_crops=2)
    assert ds_c.cache.shape == (2, 2, CLIP)
    assert ds_c[1][0].shape == (CLIP,)


def test_end_to_end_inference_submission(fake_data, meta):
    root, sample, stems = fake_data
    full, classes = meta
    cfg = Config()
    dev = torch.device("cpu")
    models = [BaselineCNN().eval(), PretrainedAudioModel(pretrained=False).eval()]
    row_ids, probs = predict_test(models, cfg, root / "test_soundscapes", dev, weights=[0.5, 0.5])
    assert len(row_ids) == 792 and probs.shape == (792, 234)
    assert set(row_ids) == set(sample.row_id)
    sm = smooth_windows(row_ids, probs)
    assert sm.shape == probs.shape
    # проверка формулы сглаживания на внутренних и крайних окнах
    order = [row_ids.index(f"{stems[1]}_{e}") for e in (5, 10, 15, 60, 55)]
    p = probs[order]
    assert np.allclose(sm[order[1]], 0.15 * p[0] + 0.70 * p[1] + 0.15 * p[2], atol=1e-6)
    assert np.allclose(sm[order[0]], 0.85 * p[0] + 0.15 * p[1], atol=1e-6)
    assert np.allclose(sm[order[3]], 0.85 * p[3] + 0.15 * p[4], atol=1e-6)
    unsc = unscored_species(full, classes)
    sub = build_submission(row_ids, sm, sample, classes, unsc)
    assert sub.shape == (792, 235)
    validate_submission(sub, sample, unsc)
    assert (sub[unsc] == 0.0).all().all()
    bad = sub.copy()
    bad.iloc[0, 1] = np.nan
    with pytest.raises(AssertionError):
        validate_submission(bad, sample, unsc)
    shuffled = sub.iloc[::-1].reset_index(drop=True)
    with pytest.raises(AssertionError):
        validate_submission(shuffled, sample, unsc)


def test_experiment_presets():
    e0 = make_experiment_config("exp0_baseline")
    e1 = make_experiment_config("exp1_augs")
    e2 = make_experiment_config("exp2_pretrained")
    e3 = make_experiment_config("exp3_combined")
    assert e0.cap_per_species == e1.cap_per_species == e2.cap_per_species == 100
    assert e3.cap_per_species is None and e3.secondary_weight == 0.5
    assert not e0.use_augment and e1.use_augment and not e2.use_augment and e3.use_augment
    assert e2.model == "pretrained" and e2.backbone == "tf_efficientnet_b0.ns_jft_in1k"
    assert e0.fmin == 50.0 and e0.seed == 42 and e0.num_workers == 4


def test_logmel_fp16_autocast_no_nan():
    """Регрессия падения Kaggle v1: evaluate считал log-mel внутри autocast(fp16)."""
    lm = LogMelExtractor()
    t = np.arange(CLIP) / SR
    loud = torch.tensor(0.8 * np.sin(2 * np.pi * 4000 * t), dtype=torch.float32)
    x = torch.stack([loud, loud * 0.2, torch.zeros(CLIP)])
    ref = lm(x)
    with torch.autocast("cpu", dtype=torch.float16):
        y = lm(x)
    assert y.dtype == torch.float32
    assert torch.isfinite(y).all()
    assert torch.equal(y, ref)


def test_macro_roc_auc_nan_guard():
    y = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
    p = np.array([[0.9, 0.1], [0.2, 0.8], [np.nan, 0.3], [0.1, 0.7]])
    with pytest.raises(ValueError, match="NaN/Inf"):
        macro_roc_auc(y, p)
