"""Hierarchical Bayesian Poisson model (in the spirit of Baio & Blangiardo, 2010).

Same goal equation as the Poisson model, with priors on the team strengths:

    attack[t]  ~ Normal(0, sd_attack)
    defence[t] ~ Normal(0, sd_defence)

Both sds are learned from the data, so the league decides how far teams are
pulled to the average. Predictions average over the uncertainty in the
strengths instead of using one best estimate.

Approximation: the posterior is a Gaussian around its peak (Laplace) and the
sds are point estimates (empirical Bayes). It fits in about a second or less,
so weekly backtests are cheap. Checked against full MCMC in PyMC on one Premier
League season: 1X2 probabilities differed by 0.1 points on average, 0.6 at most.
"""
import numpy as np

from src.models.goal_model import GoalModel, fit_poisson, outer


class BayesianHierarchical(GoalModel):
    """`ridge` acts only on features here: it is their prior, 1 / sd**2."""

    name = "bayesian"
    version = "v1_hierarchical"

    def __init__(self, *args, n_samples=1000, seed=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_samples = n_samples
        self.seed = seed

    def _estimate(self, X, y, w):
        t = len(self.teams_)
        groups = {"attack": slice(2, 2 + t), "defence": slice(2 + t, 2 + 2 * t)}
        self.prior_sd_ = {"attack": 0.3, "defence": 0.3}
        for _ in range(200):
            self.theta_, self.hessian_ = fit_poisson(X, y, w, self._penalty())
            self.covariance_ = np.linalg.inv(self.hessian_)
            variance = np.diag(self.covariance_)
            new = {g: max(np.sqrt(np.mean(self.theta_[s]**2 + variance[s])), 0.02)
                   for g, s in groups.items()}
            change = max(abs(new[g] - self.prior_sd_[g]) for g in groups)
            self.prior_sd_ = new
            if change < 1e-4:
                break

    def _penalty(self):
        t = len(self.teams_)
        return np.concatenate([[0.0, 0.0],
                               np.full(t, self.prior_sd_["attack"] ** -2),
                               np.full(t, self.prior_sd_["defence"] ** -2),
                               np.full(len(self.features), self.ridge)])

    def score_matrix(self, matches):
        rng = np.random.default_rng(self.seed)
        draws = rng.multivariate_normal(self.theta_, self.covariance_, self.n_samples)
        rates = np.exp(self._design(matches) @ draws.T)
        n = len(matches)
        P = np.stack([outer(self._pmf(rates[i]), self._pmf(rates[n + i])).mean(axis=0)
                      for i in range(n)])
        return P / P.sum(axis=(1, 2), keepdims=True)
