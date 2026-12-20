# FinalScore

Football match outcome prediction for the top seven European leagues, built to support betting decisions.

The project combines classical statistical models (Poisson, Dixon-Coles, Bayesian, ...) with contextual factors that are usually underrepresented: team physical and psychological condition across the season, bookmaker odds, and tactical matchups. Models are backtested walk-forward (no information leakage) and compared with the same metrics and plots.

## Main hypothesis

**H1.** Match outcomes involving teams with a high UEFA coefficient are easier to predict than those involving teams with a lower coefficient.

## Repository layout

| Folder | Purpose |
|---|---|
| `config/` | Leagues, experiments and betting settings (YAML) |
| `data/raw/<league>/` | Untouched CSVs from football-data.co.uk, one folder per league |
| `data/processed/` | Cleaned, unified match data |
| `data/features/` | Derived variables (fatigue, rest days, form, ...) |
| `data/external/` | UEFA coefficients, cup and European fixtures |
| `data/odds/` | Manually captured odds (`manual/`) and the input template |
| `src/models/<family>/<version>/` | One folder per model family and per modified version |
| `src/evaluation/` | Metrics and walk-forward backtesting |
| `src/betting/` | Expected value, staking rules, bank simulation |
| `src/visualization/` | Plot functions shared by every model and league |
| `experiments/` | One record per run (model, version, league, parameters, data used) |
| `results/` | Predictions, metrics, bank history and figures |
| `notebooks/` | Exploration only, no "official" logic |
| `reports/` | Project document, hypotheses and written results |

## Conventions

- `data/raw/` is never edited by hand. Everything else can be regenerated.
- Every model implements the interface in `src/models/base.py`.
- Model folders are named `v<number>_<short_description>` (e.g. `v2_dixon_coles`).
- Team names must match football-data.co.uk spelling everywhere, including manual odds.
- Backtests are walk-forward: a prediction for matchday N only uses data from before matchday N.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
