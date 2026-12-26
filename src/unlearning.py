"""Approximate unlearning: gradient ascent on the records to forget, and fine-tuning."""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

_cross_entropy = nn.functional.cross_entropy


@torch.no_grad()
def per_example_loss(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Cross-entropy of every record (computed from logits, so it is not clipped)."""
    return _cross_entropy(model(X), y, reduction="none")


def unlearn(
    model: nn.Module,
    forget: tuple[torch.Tensor, torch.Tensor],
    retain: tuple[torch.Tensor, torch.Tensor],
    validation: tuple[torch.Tensor, torch.Tensor],
    *,
    use_retain: bool,
    stop_at_validation: bool = True,
    max_steps: int = 200,
    learning_rate: float = 5e-4,
    retain_batch_size: int = 256,
) -> tuple[nn.Module, int]:
    """Raise the loss on the forget set and return ``(unlearned_copy, steps_taken)``.

    With ``use_retain`` the loss on a random retain batch is minimised at the same time
    (gradient difference). With ``stop_at_validation`` the loop ends once the forget-set loss is
    at least as high as the validation loss, i.e. once the forgotten records look unseen.
    """
    X_f, y_f = forget
    X_r, y_r = retain
    X_v, y_v = validation
    unlearned = copy.deepcopy(model)
    optimizer = torch.optim.Adam(unlearned.parameters(), lr=learning_rate)

    steps = 0
    while steps < max_steps:
        if stop_at_validation:
            with torch.no_grad():
                if _cross_entropy(unlearned(X_f), y_f) >= _cross_entropy(unlearned(X_v), y_v):
                    break
        optimizer.zero_grad()
        # The minus sign turns the usual descent step into ascent on the forget set.
        loss = -_cross_entropy(unlearned(X_f), y_f)
        if use_retain:
            batch = torch.randint(0, len(X_r), (retain_batch_size,), device=X_r.device)
            loss = loss + _cross_entropy(unlearned(X_r[batch]), y_r[batch])
        loss.backward()
        optimizer.step()
        steps += 1
    return unlearned, steps


def finetune(
    model: nn.Module,
    data: tuple[torch.Tensor, torch.Tensor],
    *,
    epochs: int,
    learning_rate: float,
    batch_size: int = 64,
) -> nn.Module:
    """Continue training a copy of ``model`` on ``data`` with ordinary cross-entropy.

    Fine-tuning on the retained records is a cheap unlearning baseline; fine-tuning on a few forgotten
    records is the relearning test (does forgotten knowledge come back?).
    """
    X, y = data
    tuned = copy.deepcopy(model)
    optimizer = torch.optim.Adam(tuned.parameters(), lr=learning_rate)
    for _ in range(epochs):
        for batch in torch.randperm(len(X), device=X.device).split(batch_size):
            optimizer.zero_grad()
            _cross_entropy(tuned(X[batch]), y[batch]).backward()
            optimizer.step()
    return tuned
