"""Predict one match from the command line. Run from the repository root:

    python -m src.predict premier_league Arsenal Chelsea
    python -m src.predict premier_league "Man City" Arsenal --model poisson.v1_basic
    python -m src.predict premier_league Arsenal Chelsea --model all

Trains on every CSV in data/raw/<league>/ and prints the probabilities.
"""
import argparse
from difflib import get_close_matches
from importlib import import_module
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MODELS = ROOT / "src" / "models"


def available_models():
    """Every <family>/<version> folder that has a model.py, as 'family.version'."""
    return sorted(f"{p.parent.parent.name}.{p.parent.name}" for p in MODELS.glob("*/*/model.py"))


def load_league(league):
    files = sorted((RAW / league).glob("*.csv"))
    if not files:
        ready = sorted({p.parent.name for p in RAW.glob("*/*.csv")})
        raise SystemExit(f"No CSVs for '{league}'. Leagues with data: {', '.join(ready)}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def check_team(team, matches):
    known = sorted(set(matches["HomeTeam"].dropna()) | set(matches["AwayTeam"].dropna()))
    if team not in known:
        options = get_close_matches(team, known, n=3, cutoff=0.4) or known
        raise SystemExit(f"Unknown team '{team}'. Did you mean: {', '.join(options)}?")


def main():
    models = available_models()
    parser = argparse.ArgumentParser(prog="python -m src.predict", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("league", help="folder name in data/raw")
    parser.add_argument("home")
    parser.add_argument("away")
    parser.add_argument("--model", default="poisson.v2_dixon_coles", choices=models + ["all"])
    args = parser.parse_args()

    matches = load_league(args.league)
    check_team(args.home, matches)
    check_team(args.away, matches)
    fixture = pd.DataFrame({"HomeTeam": [args.home], "AwayTeam": [args.away]})

    rows = {}
    for name in models if args.model == "all" else [args.model]:
        model = import_module(f"src.models.{name}").Model()
        model.fit(matches)
        p = model.predict_proba(fixture).iloc[0]
        rows[name] = {"home win": f"{p['p_home']:.1%}", "draw": f"{p['p_draw']:.1%}",
                      "away win": f"{p['p_away']:.1%}"}
        if hasattr(model, "predict_goals"):
            g = model.predict_goals(fixture).iloc[0]
            rows[name] |= {"exp. goals": f"{g['exp_home_goals']:.2f} - {g['exp_away_goals']:.2f}",
                           "likeliest": g["likeliest_score"]}

    print(f"\n{args.home} vs {args.away} ({len(matches)} matches loaded)\n")
    print(pd.DataFrame(rows).T.fillna("").to_string())


if __name__ == "__main__":
    main()
