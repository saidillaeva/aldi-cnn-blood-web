"""Аугментация обучающих изображений.

augment()      — геометрия: поворот ±15°, отражения, сдвиг ±5 пикселей (ALDI-CNN);
color_jitter() — небольшое изменение окраски (вариант ALDI-CNN-color).
Используются только при обучении, на валидации и тесте изображения не меняются.
"""
import math

import torch
import torch.nn.functional as F


def augment(x):
    """Случайные геометрические преобразования пакета (N,3,64,64). Цвет не меняется:
    окраска — диагностический признак."""
    n = x.shape[0]
    angle = (torch.rand(n) * 30 - 15) * math.pi / 180           # ±15°
    flip_x = torch.where(torch.rand(n) < 0.5, -1.0, 1.0)          # горизонтальное отражение
    flip_y = torch.where(torch.rand(n) < 0.5, -1.0, 1.0)          # вертикальное отражение
    shift = (torch.rand(n, 2) * 10 - 5) * 2 / 64                  # ±5 пикселей
    cos, sin = torch.cos(angle), torch.sin(angle)
    theta = torch.stack([
        torch.stack([cos * flip_x, -sin * flip_y, shift[:, 0]], 1),
        torch.stack([sin * flip_x, cos * flip_y, shift[:, 1]], 1),
    ], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def color_jitter(x):
    """Цветовая аугментация «окраски» для пакета (N,3,64,64), значения 0…255.

    Мазки разных лабораторий и партий красителя окрашены по-разному (светлее, темнее,
    фиолетовее). Чтобы модель не привыкала к одной окраске, при обучении слегка меняем:
      — интенсивность каждого канала (±12 %) — сдвиг оттенка красителя;
      — общую яркость (±10 %) и контраст (±15 %) внутри клетки.
    Изменения умеренные: цвет остаётся диагностическим признаком (паразит — тёмно-фиолетовый),
    модель лишь перестаёт зависеть от точного оттенка. Чёрный фон вокруг клетки не меняется."""
    n = x.shape[0]
    cell = (x.sum(1, keepdim=True) > 0).float()                       # маска клетки
    gain = 1 + (torch.rand(n, 3, 1, 1) * 0.24 - 0.12)
    bright = 1 + (torch.rand(n, 1, 1, 1) * 0.2 - 0.1)
    contrast = 1 + (torch.rand(n, 1, 1, 1) * 0.3 - 0.15)
    mean = (x * cell).sum((1, 2, 3), keepdim=True) / (cell.sum((1, 2, 3), keepdim=True) * 3 + 1e-6)
    y = ((x * gain * bright - mean) * contrast + mean).clamp(0, 255)
    return y * cell
