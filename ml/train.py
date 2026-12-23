"""Обучение одной модели.

Параметры обучения — как в статье: Adam, learning rate 0,001, batch 32, 10 эпох,
функция потерь — перекрёстная энтропия. Аугментация (только для ALDI-CNN):
поворот ±15°, отражения по горизонтали и вертикали, сдвиг ±5 пикселей.

Запуск:
  python ml/train.py --model aldi --seed 1             основной эксперимент (тест — часть 0)
  python ml/train.py --model base --seed 1
  python ml/train.py --model aldi-noBN --seed 1        абляция: ALDI-CNN без BatchNorm
  python ml/train.py --model aldi --fold 3             кросс-валидация: тест — часть 3
Результат: папка ml/runs/<модель>_f<часть>_s<seed>/ с весами, историей и метриками.
"""
import argparse
import csv
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from augment import augment, color_jitter
from common import DATA_CACHE, RUNS
from metrics import binary_metrics, threshold_for_recall
from models import VARIANTS, build, count_params


@torch.no_grad()
def predict(model, X, batch=512):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).permute(0, 3, 1, 2).float()
        out.append(torch.softmax(model(xb), 1)[:, 0].numpy())
    return np.concatenate(out)                                    # P(Parasitized)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=VARIANTS, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fold", type=int, default=0, help="часть для теста (0…6); валидация — следующая часть")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    use_aug = VARIANTS[a.model][1]          # аугментация: у ALDI-CNN да, у Base-CNN нет

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    cache = DATA_CACHE / "dataset64.npz"
    if not cache.exists():
        raise SystemExit(f"Нет файла {cache}. Сначала подготовьте данные: "
                         "python ml/prepare_data.py --data путь/к/cell_images")
    data = np.load(cache)
    fold, X, y = data["fold"], data["X"], data["y"]
    val_fold = (a.fold + 1) % 7
    split_idx = {"test": np.where(fold == a.fold)[0], "val": np.where(fold == val_fold)[0],
           "train": np.where((fold != a.fold) & (fold != val_fold))[0]}
    d = {f"{k}_{s}": arr[i] for s, i in split_idx.items() for k, arr in (("X", X), ("y", y))}
    Xtr, ytr = d["X_train"], d["y_train"]
    mean_rgb = (Xtr.reshape(-1, 3).mean(0) / 255.0).tolist()     # среднее только по обучающей выборке

    model = build(a.model, mean_rgb)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    out = RUNS / f"{a.model}_f{a.fold}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{a.model}: {count_params(model)} параметров, аугментация: {use_aug}, "
          f"обучающих изображений: {len(Xtr)}")

    history, t0 = [], time.perf_counter()
    for epoch in range(1, a.epochs + 1):
        model.train()
        order = np.random.permutation(len(Xtr))
        loss_sum = correct = 0
        for i in range(0, len(order) - a.batch + 1, a.batch):     # неполный последний пакет отбрасывается
            idx = order[i:i + a.batch]
            xb = torch.from_numpy(Xtr[idx]).permute(0, 3, 1, 2).float()
            yb = torch.from_numpy(ytr[idx]).long()
            if use_aug:
                xb = augment(xb)
            if use_aug == "color":
                xb = color_jitter(xb)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += loss.item() * len(idx)
            correct += (logits.argmax(1) == yb).sum().item()
        n_seen = len(order) // a.batch * a.batch
        p_val = predict(model, d["X_val"])
        val = binary_metrics(d["y_val"], p_val)
        val_loss = float(-np.mean(np.log(np.where(d["y_val"] == 0, p_val, 1 - p_val) + 1e-12)))
        row = {"epoch": epoch, "train_loss": loss_sum / n_seen, "train_acc": correct / n_seen * 100,
               "val_loss": val_loss, "val_acc": val["Accuracy"], "time_s": time.perf_counter() - t0}
        history.append(row)
        print(f"эпоха {epoch:2d}: loss {row['train_loss']:.4f}, точность обуч. {row['train_acc']:.2f}%, "
              f"валид. {row['val_acc']:.2f}% ({row['time_s']:.0f} с)")
    train_time = time.perf_counter() - t0

    # Итоговая модель — после последней эпохи (как в статье), без подбора по тесту.
    p_val, p_test = predict(model, d["X_val"]), predict(model, d["X_test"])
    tau = threshold_for_recall(d["y_val"], p_val, 0.95)
    result = {
        "model": a.model, "seed": a.seed, "fold": a.fold, "val_fold": val_fold, "params": count_params(model), "augment": use_aug,
        "epochs": a.epochs, "batch": a.batch, "lr": a.lr, "train_time_s": train_time,
        "mean_rgb": mean_rgb,
        "val@0.5": binary_metrics(d["y_val"], p_val, 0.5),
        "test@0.5": binary_metrics(d["y_test"], p_test, 0.5),
        "tau_val_recall95": tau,
        "test@tau": binary_metrics(d["y_test"], p_test, tau),
    }
    torch.save(model.state_dict(), out / "model.pt")
    np.save(out / "p_val.npy", p_val); np.save(out / "p_test.npy", p_test)
    np.save(out / "test_idx.npy", split_idx["test"]); np.save(out / "val_idx.npy", split_idx["val"])
    json.dump(result, open(out / "metrics.json", "w"), ensure_ascii=False, indent=1)
    with open(out / "history.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=history[0].keys()); w.writeheader(); w.writerows(history)
    t = result["test@0.5"]
    print(f"ТЕСТ (порог 0,5): Accuracy {t['Accuracy']:.2f}  Precision {t['Precision']:.2f}  "
          f"Recall {t['Recall']:.2f}  Specificity {t['Specificity']:.2f}  F1 {t['F1']:.2f}  "
          f"AUC {t['AUC']:.2f}   время {train_time:.0f} с")
    print(f"Сохранено в {out}")


if __name__ == "__main__":
    main()
