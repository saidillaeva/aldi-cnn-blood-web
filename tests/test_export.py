"""Проверки экспорта в ONNX (без датасета и обучения). Запуск: python -m pytest tests -v"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))

from export_onnx import OUTPUTS, export, max_difference, uncertainty_zone  # noqa: E402
from models import build  # noqa: E402


def test_onnx_matches_pytorch(tmp_path):
    torch.manual_seed(0)
    model = build("aldi", mean_rgb=(0.5, 0.4, 0.45))
    path = tmp_path / "aldi.onnx"
    export(model, path)
    X = np.random.default_rng(0).integers(0, 256, (20, 3, 64, 64))
    assert max_difference(model, path, X) < 1e-4


def test_onnx_outputs_for_gradcam(tmp_path):
    path = tmp_path / "aldi.onnx"
    export(build("aldi"), path)
    sess = ort.InferenceSession(str(path))
    assert [o.name for o in sess.get_outputs()] == OUTPUTS
    logits, features, fc1 = sess.run(None, {"image": np.zeros((3, 3, 64, 64), np.float32)})
    assert logits.shape == (3, 2)             # два класса
    assert features.shape == (3, 64, 16, 16)  # карты признаков третьего блока
    assert fc1.shape == (3, 64)
    w = np.load(tmp_path / "aldi_gradcam.npz")
    assert w["W1"].shape == (64, 16384) and w["W2"].shape == (2, 64)


def test_base_cnn_exports(tmp_path):
    path = tmp_path / "base.onnx"
    export(build("base"), path)
    logits = ort.InferenceSession(str(path)).run(["logits"], {"image": np.zeros((1, 3, 64, 64), np.float32)})[0]
    assert logits.shape == (1, 2)


def test_uncertainty_zone():
    rng = np.random.default_rng(1)
    y = np.array([0] * 500 + [1] * 500)
    p = np.concatenate([rng.uniform(0.3, 1.0, 500), rng.uniform(0.0, 0.7, 500)])
    z = uncertainty_zone(p, y)
    assert z["low"] <= 0.5 <= z["high"]
    assert (p[y == 0] < z["low"]).mean() <= 0.015       # пропущено не больше 1 % заражённых
    assert (p[y == 1] > z["high"]).mean() <= 0.015      # не больше 1 % ложных «заражена»
