"""Shared engine for the goal-based models (Poisson, Dixon-Coles, Bayesian).

    log(home goal rate) = mu + home_adv + attack[home] - defence[away] + features
    log(away goal rate) = mu            + attack[away] - defence[home] + features

Reads football-data.co.uk columns as they come, so a raw CSV can be passed
directly. A change here affects every version built on it; to try an idea on one
version only, override the method in that version's model.py.
"""
import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.models.base import BaseModel

DATE, HOME, AWAY = "Date", "HomeTeam", "AwayTeam"
HOME_GOALS, AWAY_GOALS = "FTHG", "FTAG"


class GoalModel(BaseModel):
    """
    features : names of extra variables. For each name, the matches need either
        - columns `<name>_home` and `<name>_away` (team variable: rest days,
          absences, form). The model uses own value minus opponent's value, so
          one coefficient raises one side's rate and lowers the other's; or
        - a single column `<name>` (match variable: rain, derby), which moves
          both teams' rates in the same direction.
    half_life_days : a match this old counts half as much as the newest one.
        None means every match counts the same.
    weight_column : column with your own match weights (e.g. 0.5 for friendlies).
        Multiplied with the time weights.
    ridge : pull of team strengths and feature effects towards 0. At 1.0 it
        matters in the first weeks and is negligible after a full season.
        Must be > 0, because it also makes the solution unique.
    max_goals : size of the score grid.
    """

    def __init__(self, features=(), half_life_days=None, weight_column=None,
                 ridge=1.0, max_goals=12):
        if ridge <= 0:
            raise ValueError("ridge must be > 0")
        self.features = list(features)
        self.half_life_days = half_life_days
        self.weight_column = weight_column
        self.ridge = ridge
        self.max_goals = max_goals

    # ---------------------------------------------------------------- fitting
    def fit(self, matches: pd.DataFrame) -> None:
        """Fit on played matches (rows without a score are ignored). Pass only
        matches from before the prediction date; the model does not check it."""
        m = matches.dropna(subset=[HOME_GOALS, AWAY_GOALS])
        if m.empty:
            raise ValueError("no played matches to fit on")
        self.teams_ = sorted(set(m[HOME]) | set(m[AWAY]))
        self._index = {t: i for i, t in enumerate(self.teams_)}
        self._learn_feature_scale(m)

        X = self._design(m)
        y = np.concatenate([m[HOME_GOALS], m[AWAY_GOALS]]).astype(float)
        weights = self._weights(m)
        self._estimate(X, y, np.tile(weights, 2))
        self._after_fit(m, weights)

    def _estimate(self, X, y, w):
        self.theta_, self.hessian_ = fit_poisson(X, y, w, self._penalty())

    def _after_fit(self, m, weights):
        """Hook for models that estimate something on top of the goal rates."""

    def _penalty(self):
        """One value per parameter. mu and home advantage are not penalised."""
        n_strengths = 2 * len(self.teams_) + len(self.features)
        return np.concatenate([[0.0, 0.0], np.full(n_strengths, self.ridge)])

    def _weights(self, m):
        w = np.ones(len(m))
        if self.half_life_days:
            dates = m[DATE]
            if not pd.api.types.is_datetime64_any_dtype(dates):
                dates = pd.to_datetime(dates, dayfirst=True, format="mixed")
            age = (dates.max() - dates).dt.days.to_numpy()
            w = w * 0.5 ** (age / self.half_life_days)
        if self.weight_column:
            own = m[self.weight_column].to_numpy(float)
            if np.isnan(own).any() or (own < 0).any():
                raise ValueError(f"'{self.weight_column}' has missing or negative weights")
            w = w * own
        return w

    # --------------------------------------------------------------- features
    def _raw_feature(self, m, name):
        """Values seen by the home side and by the away side."""
        if f"{name}_home" in m and f"{name}_away" in m:
            gap = (m[f"{name}_home"] - m[f"{name}_away"]).to_numpy(float)
            home, away = gap, -gap
        elif name in m:
            home = away = m[name].to_numpy(float)
        else:
            raise KeyError(f"feature '{name}' needs columns '{name}_home' and "
                           f"'{name}_away', or a single column '{name}'")
        if np.isnan(home).any():
            raise ValueError(f"feature '{name}' has missing values")
        return home, away

    def _learn_feature_scale(self, m):
        """Standardise with training data only, so nothing leaks from the future."""
        self._scale = {}
        for name in self.features:
            both = np.concatenate(self._raw_feature(m, name))
            self._scale[name] = (both.mean(), both.std() or 1.0)

    def _design(self, m):
        """Rows: all home sides, then all away sides.
        Columns: mu, home advantage, attacks, defences, features."""
        n, t = len(m), len(self.teams_)
        X = np.zeros((2 * n, 2 + 2 * t + len(self.features)))
        X[:, 0] = 1
        X[:n, 1] = 1
        for offset, attacking, defending in ((0, HOME, AWAY),
                                             (n, AWAY, HOME)):
            for r, (a, d) in enumerate(zip(m[attacking], m[defending]), offset):
                # A team not seen in training stays at 0 = league average.
                if a in self._index:
                    X[r, 2 + self._index[a]] = 1
                if d in self._index:
                    X[r, 2 + t + self._index[d]] = -1
        for k, name in enumerate(self.features):
            mean, std = self._scale[name]
            X[:, 2 + 2 * t + k] = (np.concatenate(self._raw_feature(m, name)) - mean) / std
        return X

    # ------------------------------------------------------------- prediction
    def predict_rates(self, matches):
        """Expected goals for the home and away side of each match."""
        rates = np.exp(self._design(matches) @ self.theta_)
        return rates[:len(matches)], rates[len(matches):]

    def score_matrix(self, matches):
        """P(home goals = i, away goals = j), shape (matches, i, j)."""
        home, away = self.predict_rates(matches)
        grid = outer(self._pmf(home), self._pmf(away))
        return grid / grid.sum(axis=(1, 2), keepdims=True)

    def _pmf(self, rate):
        return poisson.pmf(np.arange(self.max_goals + 1), np.asarray(rate)[..., None])

    def predict_proba(self, fixtures: pd.DataFrame) -> pd.DataFrame:
        """Columns p_home, p_draw, p_away, one row per fixture."""
        P = self.score_matrix(fixtures)
        goals = np.arange(self.max_goals + 1)
        diff = goals[:, None] - goals[None, :]
        return pd.DataFrame({"p_home": P[:, diff > 0].sum(axis=1),
                             "p_draw": P[:, diff == 0].sum(axis=1),
                             "p_away": P[:, diff < 0].sum(axis=1)}, index=fixtures.index)

    def predict_goals(self, fixtures: pd.DataFrame) -> pd.DataFrame:
        """Expected goals, P(over 2.5) and the likeliest exact score."""
        P = self.score_matrix(fixtures)
        goals = np.arange(self.max_goals + 1)
        best = P.reshape(len(P), -1).argmax(axis=1)
        return pd.DataFrame({
            "exp_home_goals": (P.sum(axis=2) * goals).sum(axis=1),
            "exp_away_goals": (P.sum(axis=1) * goals).sum(axis=1),
            "p_over_2_5": P[:, goals[:, None] + goals[None, :] > 2].sum(axis=1),
            "likeliest_score": [f"{b // len(goals)}-{b % len(goals)}" for b in best],
        }, index=fixtures.index)

    # ------------------------------------------------------------- inspection
    def team_strengths(self):
        """Higher is better in both columns. 0 = league average, log scale."""
        t = len(self.teams_)
        df = pd.DataFrame({"attack": self.theta_[2:2 + t],
                           "defence": self.theta_[2 + t:2 + 2 * t]}, index=self.teams_)
        df["overall"] = df["attack"] + df["defence"]
        return df.sort_values("overall", ascending=False)

    def feature_effects(self):
        """Change in log goal rate per 1 standard deviation of each feature."""
        return pd.Series(self.theta_[2 + 2 * len(self.teams_):], index=self.features)


def outer(home_pmf, away_pmf):
    return home_pmf[..., :, None] * away_pmf[..., None, :]


def fit_poisson(X, y, w, penalty, max_iter=100, tol=1e-9):
    """Weighted, penalised Poisson regression by Newton's method.
    Returns the coefficients and the Hessian (inverse = their covariance)."""
    def objective(theta):
        eta = X @ theta
        return w @ (y * eta - np.exp(eta)) - 0.5 * penalty @ theta**2

    theta = np.zeros(X.shape[1])
    theta[0] = np.log(max((w @ y) / w.sum(), 0.1))
    value = objective(theta)
    for _ in range(max_iter):
        rate = np.exp(X @ theta)
        gradient = X.T @ (w * (y - rate)) - penalty * theta
        hessian = (X.T * (w * rate)) @ X + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        if gradient @ step < tol:
            return theta, hessian
        size = 1.0
        while objective(theta + size * step) < value and size > 1e-8:
            size /= 2
        theta = theta + size * step
        value = objective(theta)
    raise RuntimeError("Poisson fit did not converge; check features and weights")
