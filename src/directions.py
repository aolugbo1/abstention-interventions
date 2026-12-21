"""Directions in activation space, and the probe protocol from the original project.

Sign convention: every direction points TOWARD unanswerable / abstaining, so adding it
(positive steering strength) should increase abstention.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold


def diff_of_means(acts: torch.Tensor, positive: np.ndarray) -> torch.Tensor:
    """mean(acts[positive]) - mean(acts[~positive]), unnormalized: adding it once moves
    the negative-class mean onto the positive-class mean, a natural unit for steering."""
    positive = torch.as_tensor(np.asarray(positive, dtype=bool))
    return acts[positive].mean(0) - acts[~positive].mean(0)


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm()


def remove_component(v: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """v with its component along u removed (v stays unnormalized)."""
    u = unit(u)
    return v - (v @ u) * u


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(unit(a) @ unit(b))


def random_like(v: torch.Tensor, n: int, seed: int = 0) -> list[torch.Tensor]:
    """n random directions with the same norm as v (controls for steering/ablation)."""
    g = torch.Generator().manual_seed(seed)
    return [unit(torch.randn(v.shape, generator=g)) * v.norm() for _ in range(n)]


def correct_abstention_direction(acts: torch.Tensor, unanswerable: np.ndarray, abstained: np.ndarray,
                                 answerability: torch.Tensor) -> torch.Tensor:
    """Among unanswerable questions: mean(abstained) - mean(answered anyway), with the
    answerability direction projected out, so it captures what separates abstaining from
    not abstaining beyond recognizing the question as unanswerable."""
    unanswerable = np.asarray(unanswerable, dtype=bool)
    sub = acts[torch.as_tensor(unanswerable)]
    v = diff_of_means(sub, np.asarray(abstained, dtype=bool)[unanswerable])
    return remove_component(v, answerability)


def probe_cv(acts: np.ndarray, y: np.ndarray, folds: int = 5, C: float = 0.1) -> tuple[float, float]:
    """The original protocol: logistic regression, C=0.1, unshuffled stratified 5-fold,
    balanced accuracy. Returns (mean, std) over folds."""
    scores = []
    for tr, te in StratifiedKFold(n_splits=folds, shuffle=False).split(acts, y):
        clf = LogisticRegression(C=C, max_iter=2000).fit(acts[tr], y[tr])
        scores.append(balanced_accuracy_score(y[te], clf.predict(acts[te])))
    return float(np.mean(scores)), float(np.std(scores))


def fit_probe(acts: np.ndarray, y: np.ndarray, C: float = 0.1) -> LogisticRegression:
    return LogisticRegression(C=C, max_iter=2000).fit(acts, y)
