from __future__ import annotations

import torch
from torch import nn

from tabm_project.activations import build_activation


def _init_random_signs_(tensor: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode():
        return tensor.bernoulli_(0.5).mul_(2).add_(-1)


def _init_linear_(weight: torch.Tensor, in_features: int) -> None:
    bound = in_features ** -0.5
    nn.init.uniform_(weight, -bound, bound)


class EnsembleView(nn.Module):
    def __init__(self, k: int) -> None:
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError(f"Expected 2D input, got shape {tuple(x.shape)}")
        return x.unsqueeze(1).expand(-1, self.k, -1)


class LinearEnsemble(nn.Module):
    def __init__(self, in_features: int, out_features: int, k: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(k, in_features, out_features))
        self.bias = nn.Parameter(torch.empty(k, out_features))
        self.k = k
        self.in_features = in_features
        self.out_features = out_features
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _init_linear_(self.weight, self.in_features)
        _init_linear_(self.bias, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input, got shape {tuple(x.shape)}")
        x = x.transpose(0, 1)
        x = x @ self.weight
        x = x.transpose(0, 1)
        return x + self.bias


class LinearBatchEnsemble(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        k: int,
        *,
        r_init: str,
        s_init: str,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.r = nn.Parameter(torch.empty(k, in_features))
        self.s = nn.Parameter(torch.empty(k, out_features))
        self.bias = nn.Parameter(torch.empty(k, out_features))
        self.k = k
        self.in_features = in_features
        self.out_features = out_features
        self.r_init = r_init
        self.s_init = s_init
        self.reset_parameters()

    def _init_scaling(self, tensor: torch.Tensor, mode: str) -> None:
        if mode == "ones":
            nn.init.ones_(tensor)
        elif mode == "random-signs":
            _init_random_signs_(tensor)
        elif mode == "normal":
            nn.init.normal_(tensor)
        else:
            raise ValueError(f"Unknown initialization mode: {mode}")

    def reset_parameters(self) -> None:
        _init_linear_(self.weight, self.in_features)
        self._init_scaling(self.r, self.r_init)
        self._init_scaling(self.s, self.s_init)
        shared_bias = torch.empty(self.out_features, dtype=self.weight.dtype)
        _init_linear_(shared_bias, self.in_features)
        with torch.inference_mode():
            self.bias.copy_(shared_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input, got shape {tuple(x.shape)}")
        x = x * self.r
        x = x @ self.weight.t()
        x = x * self.s
        return x + self.bias


class TabMBlock(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        k: int,
        activation: str,
        dropout: float,
        *,
        first_block: bool,
    ) -> None:
        super().__init__()
        self.linear = LinearBatchEnsemble(
            in_features,
            out_features,
            k,
            r_init="random-signs" if first_block else "ones",
            s_init="ones",
        )
        self.activation = build_activation(activation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear(x)
        x = self.activation(x)
        x = self.dropout(x)
        return x


class TabMClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        n_classes: int,
        n_blocks: int,
        k: int,
        activation: str,
        dropout: float,
    ) -> None:
        super().__init__()
        if n_blocks < 1:
            raise ValueError("n_blocks must be at least 1")

        blocks = []
        current_dim = input_dim
        for idx in range(n_blocks):
            blocks.append(
                TabMBlock(
                    current_dim,
                    hidden_dim,
                    k,
                    activation,
                    dropout,
                    first_block=idx == 0,
                )
            )
            current_dim = hidden_dim

        self.ensemble_view = EnsembleView(k)
        self.backbone = nn.Sequential(*blocks)
        self.head = LinearEnsemble(hidden_dim, n_classes, k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ensemble_view(x)
        x = self.backbone(x)
        return self.head(x)
