"""Common interface that every model in FinalScore must implement."""
from abc import ABC, abstractmethod

import pandas as pd


class BaseModel(ABC):
    """All models receive the same data and return the same output format."""

    name: str = "base"
    version: str = "v0"

    @abstractmethod
    def fit(self, matches: pd.DataFrame) -> None:
        """Train using only matches played before the prediction date."""

    @abstractmethod
    def predict_proba(self, fixtures: pd.DataFrame) -> pd.DataFrame:
        """Return columns: p_home, p_draw, p_away (one row per fixture)."""
