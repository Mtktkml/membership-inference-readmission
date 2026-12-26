"""Evaluate one trained target model against the loss attack and, optionally, the shadow attack."""
from __future__ import annotations

import numpy as np

from .attacks import ShadowAttack, loss_attack_scores
from .data import Split
from .metrics import accuracy, attack_metrics, utility_metrics
from .models import QueryAPI


def evaluate_probs(
    p_in: np.ndarray,
    y_in: np.ndarray,
    p_out: np.ndarray,
    y_out: np.ndarray,
    p_test: np.ndarray,
    y_test: np.ndarray,
    shadow_attack: ShadowAttack | None = None,
) -> dict:
    """Metrics of a target from its predicted probabilities on members, non-members and the test block.

    See ``evaluate_target`` for the returned keys.
    """
    result: dict = {"train_acc": accuracy(p_in, y_in)}
    result.update({f"test_{k}": v for k, v in utility_metrics(p_test, y_test).items()})

    scores = {"loss": (loss_attack_scores(p_in, y_in), loss_attack_scores(p_out, y_out))}
    if shadow_attack is not None:
        scores["shadow"] = (shadow_attack.score(p_in, y_in), shadow_attack.score(p_out, y_out))
    for attack, (member_scores, nonmember_scores) in scores.items():
        result.update({f"{k}_{attack}": v for k, v in attack_metrics(member_scores, nonmember_scores).items()})

    result["_scores"] = {
        f"{attack}_{group}": values
        for attack, pair in scores.items()
        for group, values in zip(("members", "nonmembers"), pair)
    }
    return result


def evaluate_target(
    api: QueryAPI,
    X: np.ndarray,
    y: np.ndarray,
    split: Split,
    shadow_attack: ShadowAttack | None = None,
) -> dict:
    """Utility on the held-out test set and the leakage of every attack (members vs non-members).

    Utility is measured on ``split.test``; splits without a test block (the legacy split) fall back
    to the non-members. The returned ``_scores`` entry holds the per-record attack scores; the
    experiment runner stores it next to the JSON record and removes it before writing the JSON.

    Keys: ``train_acc`` (members), ``test_*`` (utility), and for each attack ``<metric>_<attack>``
    with metric in auc, tpr_fpr1, tpr_fpr01, adv and attack in loss, shadow.
    """
    test_ids = split.test if len(split.test) else split.nonmembers
    return evaluate_probs(
        api.predict_proba(X[split.members]), y[split.members],
        api.predict_proba(X[split.nonmembers]), y[split.nonmembers],
        api.predict_proba(X[test_ids]), y[test_ids],
        shadow_attack,
    )
