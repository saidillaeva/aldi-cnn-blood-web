"""Архитектуры Base-CNN и ALDI-CNN.

Вход: тензор (N, 3, 64, 64) со значениями пикселей 0…255.
Нормализация (деление на 255 и вычитание среднего по каналам) встроена в модель,
поэтому веб-системе достаточно уменьшить картинку до 64×64 и передать её как есть.
Выход: логиты двух классов; вероятности получаются через Softmax.

Проверка: python ml/models.py
"""
import torch
from torch import nn


class Normalize(nn.Module):
    """x/255 минус среднее обучающей выборки по каналам RGB."""

    def __init__(self, mean_rgb=(0.0, 0.0, 0.0)):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean_rgb, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x):
        return x / 255.0 - self.mean


def conv_block(c_in, c_out, batch_norm, pool):
    """Свёртка 3×3 (+ BatchNorm) + ReLU (+ MaxPool 2×2)."""
    layers = [nn.Conv2d(c_in, c_out, kernel_size=3, padding=1)]   # 'same': размер не меняется
    if batch_norm:
        layers.append(nn.BatchNorm2d(c_out))
    layers.append(nn.ReLU())
    if pool:
        layers.append(nn.MaxPool2d(2))                            # размер уменьшается вдвое
    return layers


class BaseCNN(nn.Sequential):
    """Базовая сеть: два свёрточных блока (16 и 32 фильтра) + FC 64 + FC 2.
    Всего 529 570 обучаемых параметров."""

    def __init__(self, mean_rgb=(0.0, 0.0, 0.0)):
        super().__init__(
            Normalize(mean_rgb),
            *conv_block(3, 16, batch_norm=False, pool=True),      # 64×64×3  -> 32×32×16
            *conv_block(16, 32, batch_norm=False, pool=True),     # 32×32×16 -> 16×16×32
            nn.Flatten(),                                         # 16·16·32 = 8192 признака
            nn.Linear(16 * 16 * 32, 64), nn.ReLU(),
            nn.Linear(64, 2),
        )


class ALDICNN(nn.Sequential):
    """Base-CNN + BatchNorm + третий блок (64 фильтра) + Dropout 0,3 и 0,5.
    Всего 1 072 578 обучаемых параметров.

    Флаги batch_norm, dropout, block3 нужны для абляционного исследования:
    по очереди отключаем одно улучшение и смотрим, насколько меняется качество."""

    def __init__(self, mean_rgb=(0.0, 0.0, 0.0), batch_norm=True, dropout=True, block3=True):
        layers = [
            Normalize(mean_rgb),
            *conv_block(3, 16, batch_norm=batch_norm, pool=True),      # 64×64×3  -> 32×32×16
            *conv_block(16, 32, batch_norm=batch_norm, pool=True),     # 32×32×16 -> 16×16×32
        ]
        channels = 32
        if block3:
            layers += conv_block(32, 64, batch_norm=batch_norm, pool=False)  # -> 16×16×64
            channels = 64
            if dropout:
                layers.append(nn.Dropout(0.3))
        layers += [nn.Flatten(), nn.Linear(16 * 16 * channels, 64), nn.ReLU()]
        if dropout:
            layers.append(nn.Dropout(0.5))
        layers.append(nn.Linear(64, 2))
        super().__init__(*layers)


MODELS = {"base": BaseCNN, "aldi": ALDICNN}

# Варианты для обучения: имя -> (параметры ALDICNN или None для Base-CNN, аугментация).
# Аугментация: False — нет, True — геометрическая, "color" — геометрическая + цветовая.
VARIANTS = {
    "base":           (None, False),
    "aldi":           ({}, True),
    "aldi-noBN":      ({"batch_norm": False}, True),    # абляция: без BatchNorm
    "aldi-noDropout": ({"dropout": False}, True),       # абляция: без Dropout
    "aldi-noBlock3":  ({"block3": False}, True),        # абляция: без третьего блока
    "aldi-noAug":     ({}, False),                      # абляция: без аугментации
    "aldi-color":     ({}, "color"),                    # ALDI-CNN + цветовая аугментация
}


def build(variant, mean_rgb=(0.0, 0.0, 0.0)):
    kwargs, _ = VARIANTS[variant]
    return BaseCNN(mean_rgb) if kwargs is None else ALDICNN(mean_rgb, **kwargs)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Размеры выходов по слоям и число параметров.
    for name, cls in MODELS.items():
        m = cls().eval()
        x = torch.zeros(1, 3, 64, 64)
        print(f"\n{name}: параметров = {count_params(m):,}".replace(",", " "))
        for layer in m:
            x = layer(x)
            n = sum(p.numel() for p in layer.parameters())
            print(f"  {layer.__class__.__name__:12s} -> {tuple(x.shape[1:])}  параметров: {n}")
