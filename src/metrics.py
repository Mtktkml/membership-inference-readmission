"""Utility and leakage metrics computed from predicted probabilities and attack scores."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

_EPS = 1e-12


# ---- utility of the readmission model ---------------------------------------

def cross_entropy_per_example(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Negative log probability assigned to the true class (probabilities clipped at 1e-12)."""
    true_class_prob = probs[np.arange(len(y)), y]
    return -np.log(np.clip(true_class_prob, _EPS, 1.0))


def accuracy(probs: np.ndarray, y: np.ndarray) -> float:
    """Share of records whose most probable class is the true class."""
    return float((probs.argmax(axis=1) == y).mean())


def utility_metrics(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Accuracy, F1 and ROC-AUC of the readmission task, and the accuracy of always guessing the majority."""
    positive_rate = float(y.mean())
    return {
        "acc": accuracy(probs, y),
        "f1": float(f1_score(y, probs.argmax(axis=1), zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probs[:, 1])),
        "majority_acc": max(positive_rate, 1.0 - positive_rate),
    }


# ---- leakage of the attacks -------------------------------------------------

def _roc(member_scores: np.ndarray, nonmember_scores: np.ndarray):
    """ROC curve of the task "member or non-member" for the given attack scores."""
    labels = np.r_[np.ones(len(member_scores)), np.zeros(len(nonmember_scores))]
    return roc_curve(labels, np.r_[member_scores, nonmember_scores])


def membership_auc(member_scores: np.ndarray, nonmember_scores: np.ndarray) -> float:
    """AUC of separating members from non-members when a higher score means "member".

    0.5 is guessing and 1.0 is a perfect attack.
    """
    labels = np.r_[np.ones(len(member_scores)), np.zeros(len(nonmember_scores))]
    return float(roc_auc_score(labels, np.r_[member_scores, nonmember_scores]))


def tpr_at_fpr(member_scores: np.ndarray, nonmember_scores: np.ndarray, fpr: float) -> float:
    """Highest true-positive rate reachable while at most ``fpr`` of the non-members are flagged."""
    false_positive_rate, true_positive_rate, _ = _roc(member_scores, nonmember_scores)
    return float(true_positive_rate[false_positive_rate <= fpr].max())


def membership_advantage(member_scores: np.ndarray, nonmember_scores: np.ndarray) -> float:
    """Largest gap between true- and false-positive rate over all thresholds (0 = guessing, 1 = perfect)."""
    false_positive_rate, true_positive_rate, _ = _roc(member_scores, nonmember_scores)
    return float((true_positive_rate - false_positive_rate).max())


def attack_metrics(member_scores: np.ndarray, nonmember_scores: np.ndarray) -> dict[str, float]:
    """All leakage metrics of one attack: AUC, TPR at 1% and 0.1% FPR, and the membership advantage."""
    return {
        "auc": membership_auc(member_scores, nonmember_scores),
        "tpr_fpr1": tpr_at_fpr(member_scores, nonmember_scores, 0.01),
        "tpr_fpr01": tpr_at_fpr(member_scores, nonmember_scores, 0.001),
        "adv": membership_advantage(member_scores, nonmember_scores),
    }
