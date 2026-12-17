"""Проверки модели и подготовки данных. Запуск: python -m pytest tests -v"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))

from common import patient_id, prepare_image  # noqa: E402
from models import ALDICNN, BaseCNN, count_params  # noqa: E402


def test_param_counts():
    assert count_params(BaseCNN()) == 529_570
    assert count_params(ALDICNN()) == 1_072_578


def test_output_shape():
    x = torch.randint(0, 256, (4, 3, 64, 64)).float()
    for model in (BaseCNN(), ALDICNN()):
        assert model.eval()(x).shape == (4, 2)


def test_probabilities_sum_to_one():
    x = torch.randint(0, 256, (2, 3, 64, 64)).float()
    p = torch.softmax(ALDICNN().eval()(x), dim=1)
    assert torch.allclose(p.sum(dim=1), torch.ones(2))


def test_ablation_variants():
    x = torch.zeros(1, 3, 64, 64)
    for kw in ({"batch_norm": False}, {"dropout": False}, {"block3": False}):
        assert ALDICNN(**kw).eval()(x).shape == (1, 2)


def test_prepare_image_any_size():
    img = Image.new("L", (130, 97), 200)          # серая картинка другого размера
    arr = prepare_image(img)
    assert arr.shape == (64, 64, 3) and arr.dtype == np.uint8


def test_patient_id():
    assert patient_id("C100P61ThinF_IMG_20150918_144104_cell_163.png") == "C100P61"
    assert patient_id("C39P4thinF_original_IMG_20150622_105102_cell_115.png") == "C39P4"
