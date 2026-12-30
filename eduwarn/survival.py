"""WHEN will a student withdraw?  Discrete-time survival with landmarking.  Run:  python -m eduwarn.survival

At a landmark day L the features are frozen (nothing after L is used). Each later 28-day period becomes one row:
"given the student is still registered at the start of the period, do they withdraw during it?"
Survival is the product of (1 - hazard). Temporal test: course run 2014J is never used for training.
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

from . import oulad
from .config import engineer
from .data import ROOT
from .models import SEED, pipeline

WIDTH, END = 28, 252
LANDMARKS = [0, 30, 90]


def horizons(landmark):
    return np.arange(landmark, END, WIDTH)


def person_period(cohort, cols, landmark):
    """One row per student per period in which they were still at risk."""
    gone = cohort.date_unregistration.fillna(np.inf).to_numpy()
    frames = []
    for k, start in enumerate(horizons(landmark)):
        at_risk = gone > start
        block = cohort.loc[at_risk, cols].copy()
        block["period"] = k
        block["event"] = (gone[at_risk] <= start + WIDTH).astype(int)
        block["student"] = cohort.id_student[at_risk].to_numpy()
        frames.append(block)
    return pd.concat(frames, ignore_index=True)


def candidates():
    return {"Logistic hazard": LogisticRegression(max_iter=5000, C=0.3),
            "XGBoost hazard": XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8,
                                            colsample_bytree=0.8, random_state=SEED, n_jobs=2, eval_metric="logloss")}


def curves(bundle, students):
    """Probability of still being registered at the end of each period, one row per student."""
    n, m = len(students), len(horizons(bundle["landmark"]))
    X = students[bundle["features"]].iloc[np.repeat(np.arange(n), m)].copy()
    X["period"] = np.tile(np.arange(m), n)
    hazard = bundle["model"].predict_proba(engineer(X))[:, 1].reshape(n, m)
    return np.cumprod(1 - hazard, axis=1)


def c_index(risk, time, event):
    """Share of comparable pairs where the student who left earlier was given the higher risk."""
    good = total = 0.0
    for i in np.where(event)[0]:
        later = time > time[i]
        total += later.sum()
        good += (risk[i] > risk[later]).sum() + 0.5 * (risk[i] == risk[later]).sum()
    return float(good / total)


def evaluate(bundle, test):
    survival = curves(bundle, test)
    landmark = bundle["landmark"]
    gone = test.date_unregistration.fillna(np.inf).to_numpy()
    ends = horizons(landmark) + WIDTH
    left = gone[:, None] <= ends[None, :]
    event = gone <= ends[-1]
    rows = [{"day": int(d), "observed_retained": float(1 - left[:, k].mean()),
             "predicted_retained": float(survival[:, k].mean()),
             "auc": float(roc_auc_score(left[:, k], 1 - survival[:, k]))} for k, d in enumerate(ends)]
    brier = np.mean((survival - (~left)) ** 2, axis=0)
    reference = np.mean((bundle["km"] - (~left)) ** 2, axis=0)  # same curve for everyone, from training data
    return {"c_index": c_index(1 - survival[:, -1], np.where(event, gone, ends[-1] + 1), event),
            "integrated_brier": float(brier.mean()), "integrated_brier_reference": float(reference.mean()),
            "horizons": rows}


def main():
    tables = oulad.read()
    out = {}
    for landmark in LANDMARKS:
        cohort = oulad.cohort(tables, landmark)
        train, test = oulad.temporal_split(cohort)
        cols = oulad.features(landmark)
        pp = person_period(train, cols, landmark)
        X, y = engineer(pp[cols + ["period"]]), pp.event.to_numpy()
        scores = {}
        for name, est in candidates().items():
            losses = []
            for tr, va in GroupKFold(3).split(X, y, pp.student):
                m = pipeline(list(X.columns), est).fit(X.iloc[tr], y[tr])
                losses.append(log_loss(y[va], m.predict_proba(X.iloc[va])[:, 1]))
            scores[name] = float(np.mean(losses))
        chosen = min(scores, key=scores.get)
        model = pipeline(list(X.columns), candidates()[chosen]).fit(X, y)
        km = np.cumprod(1 - pp.groupby("period").event.mean().to_numpy())
        bundle = {"model": model, "model_name": chosen, "features": cols, "landmark": landmark, "km": km}
        joblib.dump(bundle, ROOT / "models" / f"survival__{landmark}.joblib", compress=3)
        result = {"selected": chosen, "cv_log_loss": scores, "n_test": len(test), **evaluate(bundle, test)}
        out[str(landmark)] = result
        print(landmark, chosen, round(result["c_index"], 3), round(result["integrated_brier"], 4),
              round(result["integrated_brier_reference"], 4), flush=True)
        (ROOT / "results" / "survival.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
