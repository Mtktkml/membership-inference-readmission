"""Differentially private training (DP-SGD) through Opacus."""
from __future__ import annotations

import gc
import warnings
from dataclasses import dataclass

import numpy as np
import torch
from opacus import PrivacyEngine
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .device import DEVICE
from .models import QueryAPI, TrainConfig, build_mlp, to_tensors


@dataclass(frozen=True)
class DPConfig:
    """DP-SGD settings. ``epsilon`` is the target privacy budget for ``delta``."""

    epsilon: float
    delta: float = 1e-5
    epochs: int = 20
    batch_size: int = 128
    max_grad_norm: float = 1.0
    learning_rate: float = 1e-3
    hidden: tuple[int, ...] = TrainConfig().hidden


def train_dp_api(
    X: np.ndarray,
    y: np.ndarray,
    train_ids: np.ndarray,
    cfg: DPConfig,
    scaler_ids: np.ndarray | None = None,
) -> tuple[QueryAPI, float]:
    """Train with DP-SGD and return the model behind a query interface and the achieved epsilon."""
    # Earlier models stay reachable through Opacus hooks (reference cycles) until they are collected;
    # release them now so that a run with several DP models does not fill the GPU memory.
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    scaler = StandardScaler().fit(X[train_ids if scaler_ids is None else scaler_ids])
    # The data loader keeps its tensors on the CPU; each batch is moved to the device below.
    X_t, y_t = to_tensors(scaler, X, y, train_ids, device="cpu")
    model = build_mlp(X_t.shape[1], cfg.hidden).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=cfg.batch_size)
    engine = PrivacyEngine()
    with warnings.catch_warnings():
        # Opacus emits repeated informational UserWarnings from the underlying PyTorch hooks.
        warnings.simplefilter("ignore", category=UserWarning)
        # Opacus clips the gradient of every record to max_grad_norm and adds noise whose
        # size is derived from the target epsilon, delta and the number of epochs.
        model, optimizer, loader = engine.make_private_with_epsilon(
            module=model,
            optimizer=optimizer,
            data_loader=loader,
            epochs=cfg.epochs,
            target_epsilon=cfg.epsilon,
            target_delta=cfg.delta,
            max_grad_norm=cfg.max_grad_norm,
        )
        model.train()
        for _ in range(cfg.epochs):
            for xb, yb in loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                optimizer.zero_grad()
                torch.nn.functional.cross_entropy(model(xb), yb).backward()
                optimizer.step()
    model.eval()
    return QueryAPI(model, scaler), float(engine.get_epsilon(cfg.delta))
