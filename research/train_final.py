"""Train the final live model on ALL history (v7 configuration) and save it.
Outputs: results/final_model.joblib, results/final_threshold.json
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import run_jump_engine as rje
from data import RESULTS
from engine import load_panel
from run_jump_engine_v3 import FEATS3
from run_jump_engine_v5 import add_features_targets


def main():
    p = load_panel("global_plus")
    cal = p.dates
    D, _ = rje.build_dataset(p)
    del p
    D = D[D.market != "US"].reset_index(drop=True)
    D = add_features_targets(D, cal)
    tr = D[D.y_exec.notna()]
    mdl = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=200,
                                        l2_regularization=1.0, categorical_features=[0], random_state=0)
    mdl.fit(tr[FEATS3].values, tr.y_exec.clip(-0.3, 0.5).values)
    joblib.dump({"model": mdl, "features": FEATS3, "mkts": rje.MKTS, "trained_through": str(tr.date.max().date()),
                 "rows": len(tr)}, RESULTS / "final_model.joblib")
    hist = pd.read_parquet(RESULTS / "jump_engine_v7_candidates.parquet")
    fifth = hist.groupby("date").m.apply(lambda s: s.nlargest(5).iloc[-1] if len(s) >= 5 else s.min())
    thr = float(fifth.tail(250).median())
    json.dump({"threshold": max(thr, 0.006), "slots": 5, "weight": 0.2, "as_of": str(fifth.index.max().date())},
              open(RESULTS / "final_threshold.json", "w"), indent=1)
    print(f"trained on {len(tr):,} rows through {tr.date.max().date()}; threshold {thr:.4f}")


if __name__ == "__main__":
    main()
