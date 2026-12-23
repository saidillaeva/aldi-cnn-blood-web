"""Проверки метрик, аугментации и шага обучения (без датасета).
Запуск: python -m pytest tests -v"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))

from augment import augment, color_jitter  # noqa: E402
from metrics import binary_metrics, threshold_for_recall  # noqa: E402
from models import VARIANTS, build  # noqa: E402


def test_metrics_by_hand():
    # 0 = Parasitized (положительный класс), 1 = Uninfected
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    p = [0.9, 0.8, 0.7, 0.2, 0.6, 0.1, 0.1, 0.1]   # TP=3, FN=1, FP=1, TN=3
    m = binary_metrics(y, p)
    assert (m["TP"], m["FN"], m["FP"], m["TN"]) == (3, 1, 1, 3)
    assert m["Accuracy"] == pytest.approx(75.0)
    assert m["Precision"] == pytest.approx(75.0)
    assert m["Recall"] == pytest.approx(75.0)
    assert m["Specificity"] == pytest.approx(75.0)
    assert m["F1"] == pytest.approx(75.0)


def test_perfect_auc():
    m = binary_metrics([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])
    assert m["AUC"] == pytest.approx(100.0) and m["Accuracy"] == 100.0


def test_threshold_for_recall():
    y = [0] * 10 + [1] * 10
    p = [0.9] * 8 + [0.3, 0.3] + [0.1] * 10
    t = threshold_for_recall(y, p, target=0.95)
    assert t <= 0.3                                   # чтобы найти все 10 заражённых
    assert binary_metrics(y, p, t)["Recall"] == 100.0


def test_augment_keeps_shape():
    x = torch.rand(8, 3, 64, 64) * 255
    assert augment(x).shape == x.shape
    y = color_jitter(x)
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 255


def test_color_jitter_keeps_black_background():
    x = torch.zeros(1, 3, 64, 64)
    x[:, :, 16:48, 16:48] = 150                       # «клетка» в центре, фон чёрный
    y = color_jitter(x)
    assert torch.all(y[:, :, :8, :8] == 0)


def test_all_variants_build():
    for name in VARIANTS:
        assert build(name).eval()(torch.zeros(1, 3, 64, 64)).shape == (1, 2)


def test_training_step_reduces_loss():
    # Модель должна суметь «запомнить» 16 случайных картинок: значит, обучение работает.
    torch.manual_seed(0)
    x = torch.rand(16, 3, 64, 64) * 255
    y = torch.randint(0, 2, (16,))
    model = build("aldi")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    first = None
    for _ in range(30):
        model.train()
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        first = first or loss.item()
    assert loss.item() < first * 0.5
