"""Checks on simulated matches with known strengths. Run: python -m pytest"""
from importlib import import_module

import numpy as np
import pandas as pd
import pytest

VERSIONS = ["poisson.v1_basic", "poisson.v2_dixon_coles", "bayesian.v1_hierarchical"]


def make(version, **params):
    return import_module(f"src.models.{version}").Model(**params)


def simulate(n_teams=20, n_seasons=3, effect=0.0, seed=0):
    rng = np.random.default_rng(seed)
    attack, defence = rng.normal(0, 0.25, (2, n_teams))
    pairs = np.array([(h, a) for h in range(n_teams) for a in range(n_teams) if h != a])
    h, a = np.concatenate([rng.permutation(pairs) for _ in range(n_seasons)]).T
    x_home, x_away = rng.normal(size=(2, len(h)))
    gap = effect * (x_home - x_away)
    days = pd.to_timedelta(np.arange(len(h)) // 10 * 7, unit="D")
    matches = pd.DataFrame({
        "Date": (pd.Timestamp(2022, 8, 10) + days).strftime("%d/%m/%Y"),
        "HomeTeam": [f"T{i:02d}" for i in h], "AwayTeam": [f"T{i:02d}" for i in a],
        "FTHG": rng.poisson(np.exp(0.35 + attack[h] - defence[a] + gap)),
        "FTAG": rng.poisson(np.exp(0.10 + attack[a] - defence[h] - gap)),
        "x_home": x_home, "x_away": x_away})
    return matches, pd.DataFrame({"attack": attack, "defence": defence},
                                 index=[f"T{i:02d}" for i in range(n_teams)])


@pytest.mark.parametrize("version", VERSIONS)
def test_interface_and_recovered_strengths(version):
    matches, truth = simulate()
    model = make(version)
    model.fit(matches)
    p = model.predict_proba(matches[["HomeTeam", "AwayTeam"]].tail(30))
    assert list(p.columns) == ["p_home", "p_draw", "p_away"]
    assert list(p.index) == list(matches.index[-30:])
    assert np.allclose(p.sum(axis=1), 1) and (p > 0).all().all()
    got = model.team_strengths().loc[truth.index]
    for side in ("attack", "defence"):
        assert np.corrcoef(got[side], truth[side])[0, 1] > 0.8
    assert f"{model.name}.{model.version}" == version


@pytest.mark.parametrize("version", VERSIONS)
def test_feature_effect_is_recovered(version):
    matches, _ = simulate(effect=0.1)
    model = make(version, features=["x"])
    model.fit(matches)
    assert model.feature_effects()["x"] / model._scale["x"][1] == pytest.approx(0.1, abs=0.03)


def test_weight_two_equals_repeating_the_match():
    matches, _ = simulate(n_seasons=1)
    matches["w"] = 1 + matches.index % 2
    a, b = make("poisson.v1_basic", weight_column="w"), make("poisson.v1_basic")
    a.fit(matches)
    b.fit(matches.loc[matches.index.repeat(matches["w"])])
    assert np.allclose(a.theta_, b.theta_)


def test_dixon_coles_recovers_rho():
    matches, _ = simulate(n_seasons=30)
    model = make("poisson.v2_dixon_coles", half_life_days=None)
    model.fit(matches)
    model.rho_ = -0.10
    P, rng = model.score_matrix(matches), np.random.default_rng(1)
    cells = np.array([rng.choice(p.size, p=p.ravel()) for p in P])
    model.fit(matches.assign(FTHG=cells // P.shape[1], FTAG=cells % P.shape[1]))
    assert model.rho_ == pytest.approx(-0.10, abs=0.03)
