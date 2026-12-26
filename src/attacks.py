"""Membership inference attacks that only use the target's prediction API.

Both attacks return a score per record where a higher value means "more likely a member".
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from .metrics import cross_entropy_per_example
from .models import QueryAPI

_EPS = 1e-12


def loss_attack_scores(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Loss-threshold attack: a record the model fits unusually well is likely a training record."""
    return -cross_entropy_per_example(probs, y)


def confidence_features(probs: np.ndarray) -> np.ndarray:
    """Log of the confidence vector, the input of the shadow-model attack model."""
    return np.log(np.clip(probs, _EPS, 1.0))


class ShadowAttack:
    """Shadow-model attack (Shokri et al., 2017).

    The attacker trains look-alike models on its own data, so it knows which records were
    members of each look-alike. A classifier then learns to separate member from non-member
    confidence vectors. One classifier is trained per true class unless ``per_class`` is False.
    """

    def __init__(self, n_shadows: int = 5, shadow_size: int = 3000, per_class: bool = True, seed: int = 0):
        """Set the number and size of the shadow models.

        ``per_class`` chooses one attack classifier per true class; ``seed`` fixes the shadow draws.
        """
        self.n_shadows = n_shadows
        self.shadow_size = shadow_size
        self.per_class = per_class
        self.seed = seed
        self._models: dict[int, GradientBoostingClassifier] = {}

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        pool: np.ndarray,
        train_api: Callable[[np.ndarray], QueryAPI],
    ) -> "ShadowAttack":
        """Train the attack model.

        ``train_api`` receives the member ids of one shadow model and returns the trained
        model behind a query interface. It should reuse the target's training recipe.
        """
        # Each shadow draws twice its size from the attacker's pool: one half is trained on,
        # the other half plays the role of records the model has never seen.
        rng = np.random.RandomState(self.seed)
        all_probs, labels, membership = [], [], []
        for _ in range(self.n_shadows):
            chosen = rng.choice(pool, 2 * self.shadow_size, replace=False)
            shadow_members, shadow_nonmembers = chosen[: self.shadow_size], chosen[self.shadow_size :]
            api = train_api(shadow_members)
            for ids, is_member in ((shadow_members, 1), (shadow_nonmembers, 0)):
                all_probs.append(api.predict_proba(X[ids]))
                labels.append(y[ids])
                membership.append(np.full(len(ids), is_member))
        return self.fit_from_probs(np.vstack(all_probs), np.concatenate(labels), np.concatenate(membership))

    def fit_from_probs(self, probs: np.ndarray, labels: np.ndarray, membership: np.ndarray) -> "ShadowAttack":
        """Train the attack model from shadow-model outputs.

        ``probs`` are the shadow models' class probabilities, ``labels`` the true classes of the queried
        records and ``membership`` is 1 for records a shadow model was trained on and 0 otherwise.
        """
        F, L, M = confidence_features(probs), labels, membership

        groups = (0, 1) if self.per_class else (None,)
        self._models = {}
        for group in groups:
            selected = np.ones(len(L), dtype=bool) if group is None else L == group
            self._models[group] = GradientBoostingClassifier(random_state=self.seed).fit(
                F[selected], M[selected]
            )
        return self

    def score(self, probs: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Membership score of each queried record given the target's answers and the true labels."""
        feats = confidence_features(probs)
        if not self.per_class:
            return self._models[None].predict_proba(feats)[:, 1]
        scores = np.zeros(len(y))
        for group, model in self._models.items():
            selected = y == group
            if selected.any():
                scores[selected] = model.predict_proba(feats[selected])[:, 1]
        return scores
