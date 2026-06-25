from __future__ import annotations

from typing import Callable

import torch
from torch import nn


class Swish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class TanhReLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.where(x >= 0, x, torch.tanh(x))


class ELiSH(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sigmoid_x = torch.sigmoid(x)
        pos = x * sigmoid_x
        neg = (torch.exp(x.clamp(min=-10.0)) - 1.0) * sigmoid_x
        return torch.where(x >= 0, pos, neg)


class SeluSnake(nn.Module):
    """SELU for x<=0, x + (1/5)*sin²(2x) for x>0."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        neg = 1.0507 * (1.6733 * torch.exp(x.clamp(max=0.0)) - 1.6733)
        pos = x + 0.2 * torch.sin(2.0 * x).pow(2)
        return torch.where(x > 0, pos, neg)


class SeluMish(nn.Module):
    """SELU for x<=0, x*tanh(ln(1+eˣ)) for x>0."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        neg = 1.0507 * (1.6733 * torch.exp(x.clamp(max=0.0)) - 1.6733)
        softplus = nn.functional.softplus(x)  # numerically stable
        pos = x * torch.tanh(softplus)
        return torch.where(x > 0, pos, neg)


class CenteredSoftplus(nn.Module):
    """ln(1+eˣ) - ln(2), zero-centered softplus."""
    _ln2 = 0.6931471805599453

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.softplus(x) - self._ln2


class CustomX2Exp(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(-10.0, 10.0)
        pos = x.pow(2)
        den = 1.0 + torch.exp(-x)
        safe = den.abs() < 1e-6
        safe_den = torch.where(safe, torch.ones_like(den), den)
        neg = x / safe_den
        neg = torch.where(safe, torch.ones_like(neg), neg)
        return torch.where(x > 0, pos, neg)


def build_activation(name: str) -> nn.Module:
    registry: dict[str, Callable[[], nn.Module]] = {
        "relu": nn.ReLU,
        "gelu": nn.GELU,
        "swish": Swish,
        "mish": nn.Mish,
        "elu": nn.ELU,
        "sigmoid": nn.Sigmoid,
        "tanh": nn.Tanh,
        "leaky_relu": lambda: nn.LeakyReLU(0.01),
        "tanh_relu": TanhReLU,
        "elish": ELiSH,
        "selu": nn.SELU,
        "x2_exp": CustomX2Exp,
        "custom": CustomX2Exp,
        "selu_snake": SeluSnake,
        "selu_mish": SeluMish,
        "centered_softplus": CenteredSoftplus,
    }
    if name not in registry:
        raise KeyError(f"Unsupported activation: {name}")
    return registry[name]()


SELECTED_ACTIVATIONS = [
    "gelu",
    "swish",
    "mish",
    "elu",
    "relu",
    "sigmoid",
    "tanh",
    "leaky_relu",
    "tanh_relu",
    "elish",
    "selu",
    "x2_exp",
    "selu_snake",
    "selu_mish",
    "centered_softplus",
]
