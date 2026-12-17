"""Шаг 1. Подготовка данных.

Что делает:
  1) находит все изображения в cell_images/Parasitized и cell_images/Uninfected;
  2) делит их на обучающую, валидационную и тестовую выборки ПО ПАЦИЕНТАМ
     (клетки одного пациента целиком попадают в одну выборку) с сохранением
     доли классов — примерно 70/15/15;
  3) делит данные на 7 частей по пациентам (для кросс-валидации);
  4) приводит каждое изображение к 64×64×3 и сохраняет всё в один файл .npz,
     чтобы обучение не читало 27 тысяч файлов каждую эпоху.

Запуск:
  python ml/prepare_data.py --data путь/к/cell_images
"""
import argparse
import csv
from collections import Counter

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from common import CLASSES, DATA_CACHE, SEED, patient_id, prepare_image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="папка cell_images")
    args = ap.parse_args()

    from pathlib import Path
    root = Path(args.data)
    files, labels = [], []
    for label, cls in enumerate(CLASSES):
        found = sorted((root / cls).glob("*.png"))
        print(f"{cls}: {len(found)} файлов")
        files += found
        labels += [label] * len(found)
    if not files:
        raise SystemExit("Изображения не найдены: проверьте путь --data")
    labels = np.array(labels)
    groups = np.array([patient_id(f.name) for f in files])
    print(f"Всего: {len(files)} изображений, пациентов (препаратов): {len(set(groups))}")

    # 7 частей примерно по 14,3%: одна — тест, одна — валидация, пять — обучение.
    cv = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    folds = [test_idx for _, test_idx in cv.split(files, labels, groups)]
    fold = np.empty(len(files), dtype=np.int8)       # номер части 0…6 для кросс-валидации
    for k, idx in enumerate(folds):
        fold[idx] = k
    # Основное разбиение: часть 0 — тест, часть 1 — валидация, остальные — обучение.
    subset = np.full(len(files), "train", dtype=object)
    subset[fold == 0] = "test"
    subset[fold == 1] = "val"

    # Проверка: ни один пациент не должен оказаться в двух выборках сразу.
    by_subset = {s: set(groups[subset == s]) for s in ("train", "val", "test")}
    assert not (by_subset["train"] & by_subset["test"]), "утечка: пациент в train и test"
    assert not (by_subset["train"] & by_subset["val"]), "утечка: пациент в train и val"
    assert not (by_subset["val"] & by_subset["test"]), "утечка: пациент в val и test"

    for s in ("train", "val", "test"):
        m = subset == s
        c = Counter(labels[m])
        print(f"{s:5s}: {m.sum():6d} изобр. ({m.mean() * 100:4.1f}%), пациентов {len(by_subset[s]):3d}, "
              f"Parasitized {c[0] / m.sum() * 100:4.1f}%")

    DATA_CACHE.mkdir(parents=True, exist_ok=True)
    with open(DATA_CACHE / "split.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "class", "patient", "subset", "fold"])
        for f, y, g, s, k in zip(files, labels, groups, subset, fold):
            w.writerow([f"{CLASSES[y]}/{f.name}", CLASSES[y], g, s, k])

    print("Привожу изображения к 64×64×3 ...")
    X = np.empty((len(files), 64, 64, 3), dtype=np.uint8)
    for i, f in enumerate(files):
        with Image.open(f) as im:
            X[i] = prepare_image(im)
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1}/{len(files)}")

    np.savez(DATA_CACHE / "dataset64.npz", X=X, y=labels, fold=fold, patient=groups)
    print(f"Готово: {DATA_CACHE / 'dataset64.npz'} и {DATA_CACHE / 'split.csv'}")


if __name__ == "__main__":
    main()
