"""
experiment_log.py -- save the raw results of every experiment under experiments/.

Every notebook that trains models ends with a cell that calls save_result on its result tables:
the scores of every setting and fold, and every row's prediction where there is one. Tables and
figures can then be redrawn, and later questions answered, from experiments/*.csv without
rerunning the experiment.

    save_result(table, "m5a_grid_scores")      # -> experiments/m5a_grid_scores.csv
"""

from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "experiments"


def save_result(table, name):
    """Write a DataFrame (or a Series, or a list of dicts) to experiments/<name>.csv, index included."""
    RESULTS.mkdir(exist_ok=True)
    frame = table if isinstance(table, (pd.DataFrame, pd.Series)) else pd.DataFrame(table)
    frame.to_csv(RESULTS / f"{name}.csv")
    print(f"saved experiments/{name}.csv ({len(frame)} rows)")
