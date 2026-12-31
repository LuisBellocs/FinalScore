"""Dixon-Coles model (1997): Poisson plus a correction for low scores.

Independent Poisson misjudges 0-0, 1-0, 0-1 and 1-1. One parameter, rho, moves
probability between those four scores; rho < 0 means more 0-0 and 1-1 draws.
The paper also down-weights old matches: here a year-old match counts half by
default. Change or disable it with `half_life_days`.

Simplification: goal rates are fitted first and rho second, not jointly.
"""
import numpy as np
from scipy.optimize import minimize_scalar

from src.models.goal_model import AWAY_GOALS, HOME_GOALS, GoalModel


class DixonColes(GoalModel):
    name = "poisson"
    version = "v2_dixon_coles"

    def __init__(self, features=(), half_life_days=365, **kwargs):
        super().__init__(features=features, half_life_days=half_life_days, **kwargs)

    def _after_fit(self, m, weights):
        home, away = self.predict_rates(m)
        x, y = m[HOME_GOALS].to_numpy(int), m[AWAY_GOALS].to_numpy(int)

        # Keep all four corrected probabilities positive.
        low = max(-0.3, -0.99 / max(home.max(), away.max()))
        high = min(0.3, 0.99 / (home * away).max())

        def loss(rho):
            tau = np.ones(len(m))
            for (i, j), factor in _corrections(home, away, rho).items():
                cell = (x == i) & (y == j)
                tau[cell] = factor[cell]
            return -(weights @ np.log(tau))

        self.rho_ = minimize_scalar(loss, bounds=(low, high), method="bounded").x

    def score_matrix(self, matches):
        P = super().score_matrix(matches)
        home, away = self.predict_rates(matches)
        for (i, j), factor in _corrections(home, away, self.rho_).items():
            P[:, i, j] *= np.clip(factor, 0, None)
        return P / P.sum(axis=(1, 2), keepdims=True)


def _corrections(home, away, rho):
    return {(0, 0): 1 - home * away * rho,
            (0, 1): 1 + home * rho,
            (1, 0): 1 + away * rho,
            (1, 1): np.full(len(home), 1 - rho)}
