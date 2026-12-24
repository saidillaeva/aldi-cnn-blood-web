"""Перенос обученной модели в формат ONNX для веб-системы.

ONNX — открытый формат нейросетей. Веб-серверу и браузеру не нужен PyTorch:
модель запускается лёгкой библиотекой ONNX Runtime (на сервере и в браузере).

Запуск (после обучения):
  python ml/export_onnx.py --run aldi_f0_s1 --name aldi_cnn
Результат в папке models/:
  <имя>.onnx         модель;
  <имя>_gradcam.npz  веса полносвязных слоёв для карт Grad-CAM;
  <имя>.json         описание модели: классы, вход, зона неопределённости, метрики на тесте.
"""
import argparse
import json
import warnings

import numpy as np
import torch

from common import CLASSES, DATA_CACHE, MODELS, RUNS
from models import build

warnings.filterwarnings("ignore", category=DeprecationWarning)

OUTPUTS = ["logits", "features", "fc1_pre"]


class WithFeatures(torch.nn.Module):
    """Обёртка: тот же расчёт, что у модели, но дополнительно возвращает данные для Grad-CAM:
    features — карты признаков последнего свёрточного блока (для ALDI-CNN 64 карты 16×16),
    fc1_pre  — входы нейронов первого полносвязного слоя до ReLU."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        features = fc1_pre = None
        for layer in self.model:
            if isinstance(layer, torch.nn.Flatten):
                features = x
            x = layer(x)
            if isinstance(layer, torch.nn.Linear) and fc1_pre is None:
                fc1_pre = x
        return x, features, fc1_pre


def export(model, onnx_path):
    """Сохраняет модель в ONNX и веса для Grad-CAM рядом с ней."""
    model.eval()
    torch.onnx.export(WithFeatures(model).eval(), torch.zeros(1, 3, 64, 64), onnx_path,
                      input_names=["image"], output_names=OUTPUTS,
                      dynamic_axes={k: {0: "N"} for k in ["image"] + OUTPUTS},   # любой размер пакета
                      opset_version=13, dynamo=False)
    linears = [m for m in model if isinstance(m, torch.nn.Linear)]
    np.savez(str(onnx_path).replace(".onnx", "_gradcam.npz"),
             W1=linears[0].weight.detach().numpy(), W2=linears[1].weight.detach().numpy())


def max_difference(model, onnx_path, X):
    """Наибольшая разница вероятностей PyTorch и ONNX Runtime на изображениях X (N,3,64,64)."""
    import onnxruntime as ort
    X = X.astype(np.float32)
    with torch.no_grad():
        p_torch = torch.softmax(model.eval()(torch.from_numpy(X)), 1).numpy()
    logits = ort.InferenceSession(str(onnx_path)).run(["logits"], {"image": X})[0]
    p_onnx = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    return float(np.abs(p_torch - p_onnx).max())


def uncertainty_zone(p_val, y_val, q_low=0.01, q_high=0.99):
    """Границы зоны неопределённости по ВАЛИДАЦИОННОЙ выборке.

    Ниже нижней границы лежит не более 1 % заражённых клеток валидации,
    выше верхней — не более 1 % незаражённых. Клетки между границами система
    не решает сама, а отправляет на проверку специалисту."""
    low = min(float(np.quantile(p_val[y_val == 0], q_low)), 0.5)
    high = max(float(np.quantile(p_val[y_val == 1], q_high)), 0.5)
    return {"low": round(low, 3), "high": round(high, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="папка в ml/runs, например aldi_f0_s1")
    ap.add_argument("--name", default="aldi_cnn", help="имя файла модели в models/")
    a = ap.parse_args()

    run = RUNS / a.run
    if not (run / "model.pt").exists():
        raise SystemExit(f"Нет обученной модели {run / 'model.pt'}. Сначала: python ml/train.py ...")
    info = json.load(open(run / "metrics.json", encoding="utf-8"))
    model = build(info["model"], info["mean_rgb"])
    model.load_state_dict(torch.load(run / "model.pt"))

    MODELS.mkdir(exist_ok=True)
    onnx_path = MODELS / f"{a.name}.onnx"
    export(model, onnx_path)

    # Проверка: ONNX и PyTorch должны давать одинаковые вероятности на тестовой выборке.
    d = np.load(DATA_CACHE / "dataset64.npz")
    X_test = d["X"][np.load(run / "test_idx.npy")[:500]].transpose(0, 3, 1, 2)
    diff = max_difference(model, onnx_path, X_test)
    assert diff < 1e-4, f"ONNX расходится с PyTorch: {diff}"

    y_val = d["y"][np.load(run / "val_idx.npy")]
    model_info = {
        "file": onnx_path.name, "architecture": info["model"], "seed": info["seed"],
        "fold": info.get("fold", 0), "params": info["params"],
        "classes": CLASSES, "positive_class": CLASSES[0],
        "input": "RGB 64x64, значения 0-255, NCHW", "threshold": 0.5,
        "uncertainty_zone": uncertainty_zone(np.load(run / "p_val.npy"), y_val),
        "test_metrics@0.5": info["test@0.5"], "max_diff_onnx_vs_torch": diff,
    }
    json.dump(model_info, open(MODELS / f"{a.name}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"Сохранено: {onnx_path} (расхождение с PyTorch {diff:.1e}), "
          f"зона неопределённости {model_info['uncertainty_zone']}")


if __name__ == "__main__":
    main()
