"""Independent Poisson model (Maher, 1982).

Home and away goals are independent Poisson variables whose rates come from
team attack, team defence and home advantage. Every match counts the same.
"""
from src.models.goal_model import GoalModel


class PoissonBasic(GoalModel):
    name = "poisson"
    version = "v1_basic"
