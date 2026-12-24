"""Сводка всех экспериментов: таблицы и рисунки для главы 3 ВКР.

Разделы:
  A. Основной эксперимент — Base-CNN и ALDI-CNN, тест — часть 0, три запуска (seed 1–3):
     средние метрики, тест Макнемара, кривые обучения, матрицы ошибок, ROC-кривые.
  B. Абляция — вклад каждого улучшения ALDI-CNN (если такие запуски уже есть).

Запуск:  python ml/summarize.py
Результат: ml/report/ (*.csv, *.png и results.json со всеми ключевыми числами)
"""
import csv
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from common import DATA_CACHE, ROOT, RUNS
from metrics import binary_metrics

REPORT = ROOT / "ml" / "report"
KEYS = ["Accuracy", "Precision", "Recall", "Specificity", "F1", "AUC"]
NAMES = {"base": "Base-CNN", "aldi": "ALDI-CNN", "aldi-noBN": "ALDI-CNN без BatchNorm",
         "aldi-noDropout": "ALDI-CNN без Dropout", "aldi-noBlock3": "ALDI-CNN без 3-го блока",
         "aldi-noAug": "ALDI-CNN без аугментации", "aldi-color": "ALDI-CNN + цветовая аугментация"}
COLORS = {"base": "#8a8f98", "aldi": "#2f5f8f", "aldi-color": "#c06030"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def mean_sd(vals):
    vals = np.asarray(vals, float)
    return float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0


def fmt(vals):
    m, s = mean_sd(vals)
    return f"{m:.2f} ± {s:.2f}".replace(".", ",")


def write_csv(name, header, rows):
    with open(REPORT / name, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(header); w.writerows(rows)


def load_runs():
    runs = {}
    for f in sorted(RUNS.glob("*/metrics.json")):
        r = json.load(open(f, encoding="utf-8"))
        r["dir"] = f.parent
        runs[(r["model"], r.get("fold", 0), r["seed"])] = r
    return runs


def mcnemar_p(correct_a, correct_b):
    from scipy.stats import binomtest
    n01 = int((correct_a & ~correct_b).sum()); n10 = int((~correct_a & correct_b).sum())
    return n01, n10, float(binomtest(n01, n01 + n10).pvalue) if n01 + n10 else 1.0


def main():
    REPORT.mkdir(exist_ok=True)
    data = np.load(DATA_CACHE / "dataset64.npz")
    y_all = data["y"]
    runs = load_runs()
    out = {}

    # ---------- A. Основной эксперимент ----------
    rows, out["main"] = [], {}
    for m in ("base", "aldi"):
        rs = [runs[(m, 0, s)] for s in (1, 2, 3) if (m, 0, s) in runs]
        if not rs:
            continue
        out["main"][m] = {k: mean_sd([r["test@0.5"][k] for r in rs]) for k in KEYS}
        out["main"][m]["train_time_s"] = mean_sd([r["train_time_s"] for r in rs])
        out["main"][m]["params"] = rs[0]["params"]
        rows.append([NAMES[m], len(rs), rs[0]["params"], *[fmt([r["test@0.5"][k] for r in rs]) for k in KEYS],
                     fmt([r["train_time_s"] for r in rs])])
    write_csv("A_main.csv", ["Модель", "Запусков", "Параметров", *KEYS, "Время обучения, с"], rows)

    # Попарное сравнение (тест Макнемара) для одинаковых seed
    if ("aldi", 0, 1) not in runs:
        raise SystemExit("Нет запуска aldi_f0_s1. Сначала: python ml/train.py --model aldi --seed 1")
    y0 = y_all[np.load(runs[("aldi", 0, 1)]["dir"] / "test_idx.npy")]
    rows, out["mcnemar"] = [], []
    for s in (1, 2, 3):
        if ("aldi", 0, s) in runs and ("base", 0, s) in runs:
            ca = (np.load(runs[("aldi", 0, s)]["dir"] / "p_test.npy") >= .5) == (y0 == 0)
            cb = (np.load(runs[("base", 0, s)]["dir"] / "p_test.npy") >= .5) == (y0 == 0)
            n01, n10, p = mcnemar_p(ca, cb)
            out["mcnemar"].append({"seed": s, "aldi_only": n01, "base_only": n10, "p": p})
            rows.append([s, n01, n10, f"{p:.4f}".replace(".", ",")])
    write_csv("A_mcnemar.csv", ["seed", "Верно только ALDI-CNN", "Верно только Base-CNN", "p-значение"], rows)

    # Кривые обучения, матрицы ошибок, ROC (seed 1)
    for m in ("base", "aldi"):
        r = runs.get((m, 0, 1))
        if not r:
            continue
        hist = list(csv.DictReader(open(r["dir"] / "history.csv")))
        ep = [int(h["epoch"]) for h in hist]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, key, lab in ((a1, "acc", "Точность, %"), (a2, "loss", "Значение функции потерь")):
            ax.plot(ep, [float(h[f"train_{key}"]) for h in hist], "o-", color="#c06030", label="обучающая выборка")
            ax.plot(ep, [float(h[f"val_{key}"]) for h in hist], "s-", color=COLORS["aldi"], label="валидационная выборка")
            ax.set(xlabel="Эпоха", ylabel=lab, xticks=ep); ax.grid(alpha=.3); ax.legend(frameon=False)
        fig.savefig(REPORT / f"A_training_{m}.png"); plt.close(fig)

        t = r["test@0.5"]
        cm = np.array([[t["TP"], t["FN"]], [t["FP"], t["TN"]]])
        fig, ax = plt.subplots(figsize=(4.2, 3.8))
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=15,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Parasitized", "Uninfected"]); ax.set_yticks([0, 1], ["Parasitized", "Uninfected"])
        ax.set(xlabel="Предсказанный класс", ylabel="Истинный класс")
        fig.savefig(REPORT / f"A_confusion_{m}.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    for m in ("base", "aldi"):
        if (m, 0, 1) in runs:
            p = np.load(runs[(m, 0, 1)]["dir"] / "p_test.npy")
            fpr, tpr, _ = roc_curve(y0 == 0, p)
            ax.plot(fpr * 100, tpr * 100, color=COLORS[m], lw=2,
                    label=f"{NAMES[m]} (AUC = {roc_auc_score(y0 == 0, p) * 100:.2f} %)".replace(".", ","))
    ax.plot([0, 100], [0, 100], "k--", lw=.8)
    ax.set(xlabel="1 − специфичность, %", ylabel="Чувствительность, %", xlim=(0, 100), ylim=(0, 100))
    ax.legend(frameon=False, loc="lower right"); ax.grid(alpha=.3)
    fig.savefig(REPORT / "A_roc.png"); plt.close(fig)

    # ---------- B. Абляция ----------
    order = ["aldi-color", "aldi", "aldi-noBN", "aldi-noDropout", "aldi-noBlock3", "aldi-noAug", "base"]
    rows, out["ablation"] = [], {}
    for m in order:
        rs = [runs[(m, 0, s)] for s in (1, 2, 3) if (m, 0, s) in runs]
        if not rs:
            continue
        out["ablation"][m] = {k: mean_sd([r["test@0.5"][k] for r in rs]) for k in KEYS}
        rows.append([NAMES[m], len(rs), rs[0]["params"], *[fmt([r["test@0.5"][k] for r in rs]) for k in KEYS]])
    # время обучения в абляции не приводится: часть запусков шла параллельно с другими задачами
    write_csv("B_ablation.csv", ["Вариант", "Запусков", "Параметров", *KEYS], rows)
    if len(out["ablation"]) > 2:
        ms = [m for m in order if m in out["ablation"]]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
        for ax, k in zip(axes, ("Accuracy", "Recall", "AUC")):
            vals = [out["ablation"][m][k] for m in ms]
            ax.barh(range(len(ms)), [v[0] for v in vals], xerr=[v[1] for v in vals],
                    color=[COLORS.get(m, "#b8c4d0") if m in ("aldi", "aldi-color") else "#b8c4d0" for m in ms],
                    capsize=3)
            lo = min(v[0] - v[1] for v in vals)
            ax.set_xlim(np.floor(lo) - 1, 100 if k == "AUC" else np.ceil(max(v[0] + v[1] for v in vals)) + .5)
            ax.set_xlabel(f"{k}, %"); ax.grid(axis="x", alpha=.3)
        axes[0].set_yticks(range(len(ms)), [NAMES[m] for m in ms]); axes[0].invert_yaxis()
        fig.savefig(REPORT / "B_ablation.png"); plt.close(fig)

    json.dump(out, open(REPORT / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # Короткий вывод в терминал
    for m, v in out["main"].items():
        print(f"{NAMES[m]:10s}", "  ".join(f"{k} {v[k][0]:.2f}±{v[k][1]:.2f}" for k in KEYS))
    for t in out["mcnemar"]:
        print(f"seed {t['seed']}: верно только ALDI-CNN {t['aldi_only']}, только Base-CNN {t['base_only']}, "
              f"p = {t['p']:.4f}")
    print(f"Таблицы и рисунки: {REPORT}")


if __name__ == "__main__":
    main()
