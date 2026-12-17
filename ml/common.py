"""Общие настройки и функции, которые используют и обучение, и веб-система.

Главное правило: изображение для модели готовится ОДНОЙ функцией prepare_image().
Её вызывает и обучение, и веб-сервер, поэтому модель в браузере видит картинки
точно так же, как при обучении.
"""
from pathlib import Path
import re

import numpy as np
from PIL import Image

IMG_SIZE = 64                                # вход сети 64×64×3, как в статье
CLASSES = ["Parasitized", "Uninfected"]      # индекс 0 — заражённая клетка (положительный класс)
SEED = 42

ROOT = Path(__file__).resolve().parent.parent
DATA_CACHE = ROOT / "ml" / "cache"           # подготовленные массивы
RUNS = ROOT / "ml" / "runs"                  # результаты обучения
MODELS = ROOT / "models"                     # готовые модели для веб-системы


def prepare_image(img: Image.Image) -> np.ndarray:
    """PIL-изображение любого размера -> массив uint8 формы 64×64×3 (RGB).

    Сжатие без сохранения пропорций, как в исходном исследовании:
    клетки в датасете уже вырезаны и почти квадратные.
    """
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def patient_id(filename: str) -> str:
    """Идентификатор пациента/препарата из имени файла NIH Malaria Dataset.

    Пример: 'C100P61ThinF_IMG_20150918_144104_cell_163.png' -> 'C100P61'.
    Все клетки одного препарата должны попадать в одну выборку,
    иначе модель «узнаёт» препарат, и оценка получается завышенной.
    """
    name = Path(filename).name
    m = re.match(r"^(.*?)_?thinF", name, flags=re.IGNORECASE)
    return m.group(1) if m else name.split("_")[0]
