"""Модели (Техдизайн §6 + правки Архи и Бехтерева). Все возвращают сырые логиты [B, C]."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def init_head_bias(linear: nn.Linear, num_classes: int) -> None:
    """bias = -log(C - 1) ≈ -5.45 для C=234: стабильная первая эпоха (правка Бехтерева)."""
    if linear.bias is not None:
        nn.init.constant_(linear.bias, -math.log(max(num_classes - 1, 1)))


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(F.relu(self.bn(self.conv(x)), inplace=True), 2)


class BaselineCNN(nn.Module):
    """4 блока Conv-BN-ReLU-MaxPool (32→64→128→256) + concat(AvgPool, MaxPool) 512 → Dropout → 234."""

    def __init__(self, num_classes: int = 234, channels=(32, 64, 128, 256), dropout: float = 0.3) -> None:
        super().__init__()
        blocks, cin = [], 1
        for c in channels:
            blocks.append(ConvBlock(cin, c))
            cin = c
        self.features = nn.Sequential(*blocks)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(2 * cin, num_classes)
        init_head_bias(self.head, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        h = torch.cat([self.avg_pool(h).flatten(1), self.max_pool(h).flatten(1)], dim=1)
        return self.head(self.dropout(h))


class GeM(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), (x.size(-2), x.size(-1))).pow(1.0 / self.p)


class PretrainedAudioModel(nn.Module):
    """2D-сеть timm с весами ImageNet, in_chans=1, num_classes=234 (правка Архи)."""

    def __init__(self, backbone_name: str = "tf_efficientnet_b0.ns_jft_in1k", num_classes: int = 234,
                 pretrained: bool = True, drop_rate: float = 0.2, use_gem: bool = False) -> None:
        super().__init__()
        import timm

        kwargs = dict(pretrained=pretrained, in_chans=1, num_classes=0 if use_gem else num_classes,
                      drop_rate=drop_rate)
        if use_gem:
            kwargs["global_pool"] = ""
        self.backbone = timm.create_model(backbone_name, **kwargs)
        self.use_gem = use_gem
        if use_gem:
            self.pool = GeM()
            self.head = nn.Linear(self.backbone.num_features, num_classes)
            self.drop = nn.Dropout(drop_rate)
        else:
            self.head = self.backbone.get_classifier()
        if isinstance(self.head, nn.Linear):
            init_head_bias(self.head, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_gem:
            h = self.pool(self.backbone(x)).flatten(1)
            return self.head(self.drop(h))
        return self.backbone(x)


def build_model(model: str, num_classes: int = 234, backbone: str = "tf_efficientnet_b0.ns_jft_in1k",
                pretrained: bool = True, drop_rate: float = 0.2, use_gem: bool = False) -> nn.Module:
    if model == "baseline_cnn":
        return BaselineCNN(num_classes=num_classes)
    if model == "pretrained":
        return PretrainedAudioModel(backbone, num_classes, pretrained, drop_rate, use_gem)
    raise ValueError(f"Неизвестная модель {model!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Совместимость с именами из Техдизайна §3.2
PretrainedBackbone = PretrainedAudioModel
