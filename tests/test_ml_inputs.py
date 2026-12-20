"""ML delay-odds checks: chronological training, baseline gate, and exact hand-off to the simulator."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import assumptions as A
from src import ml_inputs as ML
from src.voyage_model import VoyagePlan
from src.laytime_engine import ContractTerms
from datetime import datetime

V = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "synthetic_voyages.csv"))


def _plan(tight=False, q=1.0):
    return VoyagePlan("T", datetime(2026, 12, 15, 8), "Aframax", 95_000, 100_000, ContractTerms(),
                      "x", q, tight, 0.0, 4_300)


def test_models_train_and_gate():
    m = ML.train(V)
    assert set(m) == {"berth_busy", "congestion_wait", "ullage_short", "ullage_wait", "weather_berthing", "shore_speed"}
    for d in m.values():
        if d.used:
            assert d.model_score < d.baseline_score     # used only if it beats the baseline


def test_simulator_reproduces_ml_odds():
    m = ML.train(V)
    for tight in (False, True):
        plan = _plan(tight)
        p = ML.apply_to_params(m, plan, A.BASELINE)
        pr = ML.ml_predictions(m, plan)
        if m["ullage_short"].used:
            implied = min(1.0, p.p_ullage_not_ready * 1.9) if tight else p.p_ullage_not_ready * 0.5
            assert abs(implied - pr["ullage_short"]) < 1e-9
        if m["berth_busy"].used:
            assert abs(p.berth_occupied_override - pr["berth_busy"]) < 1e-9 and p.berth_queue_override == 1.0


def test_missing_columns_rejected():
    try:
        ML.train(V.drop(columns=["queue_index"]))
    except ValueError:
        return
    raise AssertionError("missing column not detected")


if __name__ == "__main__":
    test_models_train_and_gate(); test_simulator_reproduces_ml_odds(); test_missing_columns_rejected()
    print("ML input tests passed")
