"""Target model, training loop, and the query-only interface an attacker sees."""
from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from .device import DEVICE


@dataclass(frozen=True)
class TrainConfig:
    """Hyper-parameters of the standard (non-private) training recipe."""

    epochs: int = 150
    dropout: float = 0.0
    weight_decay: float = 0.0
    learning_rate: float = 1e-3
    batch_size: int = 128
    hidden: tuple[int, ...] = (256, 128)


def set_seed(seed: int) -> None:
    """Seed the global NumPy and PyTorch generators."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_mlp(n_features: int, hidden: tuple[int, ...] = (256, 128), dropout: float = 0.0) -> nn.Sequential:
    """Fully connected network with ReLU activations and two output logits."""
    layers: list[nn.Module] = []
    width = n_features
    for size in hidden:
        layers += [nn.Linear(width, size), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        width = size
    layers.append(nn.Linear(width, 2))
    return nn.Sequential(*layers)


def train_mlp(
    X: torch.Tensor,
    y: torch.Tensor,
    cfg: TrainConfig,
    snapshot_epochs: Collection[int] = (),
    on_snapshot: Callable[[int, nn.Module], None] | None = None,
) -> nn.Sequential:
    """Train with AdamW on already scaled tensors and return the model in eval mode.

    After each epoch listed in ``snapshot_epochs`` (counted from 1) the model is put in eval mode
    and passed to ``on_snapshot(epoch, model)``, which makes it possible to follow a metric over
    the training time with a single training run.
    """
    model = build_mlp(X.shape[1], cfg.hidden, cfg.dropout).to(X.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    loss_fn = nn.functional.cross_entropy
    model.train()
    for epoch in range(1, cfg.epochs + 1):
        for batch in torch.randperm(len(X), device=X.device).split(cfg.batch_size):
            optimizer.zero_grad()
            loss_fn(model(X[batch]), y[batch]).backward()
            optimizer.step()
        if on_snapshot is not None and epoch in snapshot_epochs:
            model.eval()
            on_snapshot(epoch, model)
            model.train()
    model.eval()
    return model


class QueryAPI:
    """What the attacker can use: raw records in, class probabilities out.

    The scaler and the weights stay private to this object.
    """

    def __init__(self, model: nn.Module, scaler: StandardScaler):
        """Wrap a trained model together with the scaler fitted on its training data."""
        self._model = model
        self._scaler = scaler

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Scale the raw records and return the class probabilities of the model."""
        scaled = torch.tensor(self._scaler.transform(X), dtype=torch.float32, device=DEVICE)
        return torch.softmax(self._model(scaled), dim=1).cpu().numpy()


def to_tensors(
    scaler: StandardScaler,
    X: np.ndarray,
    y: np.ndarray,
    ids: np.ndarray,
    device: torch.device | str = DEVICE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale the selected rows and convert features and labels to tensors on ``device``."""
    return (
        torch.tensor(scaler.transform(X[ids]), dtype=torch.float32, device=device),
        torch.tensor(y[ids], dtype=torch.long, device=device),
    )


def fit_query_api(
    X: np.ndarray,
    y: np.ndarray,
    train_ids: np.ndarray,
    cfg: TrainConfig,
    scaler_ids: np.ndarray | None = None,
) -> QueryAPI:
    """Fit a scaler and train a model on ``train_ids``; return it behind a query interface.

    ``scaler_ids`` selects the rows used to compute the normalisation statistics and defaults
    to the training rows.
    """
    scaler = StandardScaler().fit(X[train_ids if scaler_ids is None else scaler_ids])
    X_t, y_t = to_tensors(scaler, X, y, train_ids)
    return QueryAPI(train_mlp(X_t, y_t, cfg), scaler)
