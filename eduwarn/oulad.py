"""Large-scale study on OULAD (32,593 course registrations).  Run:  python -m eduwarn.oulad

Differences from the smaller studies, on purpose:
* temporal test: the latest course run (2014J) is never seen in training;
* a student never appears in both training and test;
* at day D only students still registered are scored, using only work submitted by day D.
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from . import explain, metrics
from .config import CATEGORICAL, engineer
from .data import DATA, ROOT
from .models import SEED, candidates, pipeline

RESULTS, MODELS = ROOT / "results", ROOT / "models"
TEST_RUN = "2014J"
KEY = ["code_module", "code_presentation", "id_student"]
STAGES = {"day_0": 0, "day_30": 30, "day_90": 90}
TEXT = ["code_module", "region", "highest_education", "imd_band", "age_band"]
BASE = TEXT + ["num_of_prev_attempts", "studied_credits", "date_registration"]
PROGRESS = ["assessments_due", "assessments_submitted", "submission_rate", "mean_score", "min_score",
            "mean_days_late", "days_since_last_submission"]
CATEGORICAL.update(TEXT)


def read():
    return {n: pd.read_csv(DATA / "oulad" / f"{n}.csv.gz", na_values="?")
            for n in ("studentInfo", "studentRegistration", "studentAssessment", "assessments")}


def levels_of(tables):
    info = tables["studentInfo"]
    return {c: sorted(info[c].fillna("unknown").astype(str).unique()) for c in TEXT}


def cohort(tables, day):
    """One row per registration still active at `day`, described only by what is known then."""
    df = tables["studentInfo"].merge(tables["studentRegistration"], on=KEY, how="left")
    active = df.date_unregistration.isna() | (df.date_unregistration > day)
    registered = df.date_registration.isna() | (df.date_registration <= day)
    df = df[active & registered].copy()
    df["date_registration"] = df.date_registration.fillna(0)
    if day > 0:
        due = tables["assessments"]
        due = due[(due.assessment_type != "Exam") & (due.date <= day)]
        n_due = due.groupby(KEY[:2]).size().rename("assessments_due")
        done = tables["studentAssessment"].merge(tables["assessments"], on="id_assessment")
        done = done[(done.is_banked == 0) & (done.date_submitted <= day) & (done.assessment_type != "Exam")]
        done = done.assign(late=done.date_submitted - done.date)
        agg = done.groupby(KEY).agg(assessments_submitted=("score", "size"), mean_score=("score", "mean"),
                                    min_score=("score", "min"), mean_days_late=("late", "mean"),
                                    last=("date_submitted", "max"))
        df = df.join(n_due, on=KEY[:2]).join(agg, on=KEY)
        df[["assessments_due", "assessments_submitted"]] = df[["assessments_due", "assessments_submitted"]].fillna(0)
        df["submission_rate"] = (df.assessments_submitted / df.assessments_due.replace(0, np.nan)).fillna(0).clip(0, 1)
        df["days_since_last_submission"] = day - df.pop("last")
        for c, missing in (("mean_score", -1), ("min_score", -1), ("mean_days_late", 0),
                           ("days_since_last_submission", day + 30)):
            df[c] = df[c].fillna(missing)
    for c, values in levels_of(tables).items():
        df[c] = df[c].fillna("unknown").astype(str).map({v: i for i, v in enumerate(values)})
    df["y"] = (df.final_result == "Withdrawn").astype(int)
    return df.reset_index(drop=True)


def features(day):
    return BASE + (PROGRESS if day > 0 else [])


def temporal_split(df):
    test = df[df.code_presentation == TEST_RUN]
    train = df[(df.code_presentation != TEST_RUN) & ~df.id_student.isin(test.id_student)]
    return train.reset_index(drop=True), test.reset_index(drop=True)


class Calibrated:
    """A fitted pipeline plus a calibrator learned on grouped out-of-fold scores."""

    def __init__(self, model, calibrator, kind):
        self.model, self.calibrator, self.kind = model, calibrator, kind

    @staticmethod
    def scores(model, X):
        if hasattr(model, "decision_function"):
            return model.decision_function(X)
        p = np.clip(model.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    @staticmethod
    def apply(calibrator, kind, s):
        return (calibrator.predict_proba(s.reshape(-1, 1))[:, 1] if kind == "sigmoid"
                else calibrator.predict(s))

    def predict_proba(self, X):
        p = self.apply(self.calibrator, self.kind, self.scores(self.model, X))
        return np.c_[1 - p, p]


def fit(name, X, y, groups, n_iter=6):
    cv = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(X, y, groups))
    if name == "SVM":  # exact kernel SVM is too slow at this size: approximate RBF kernel + linear SVM
        base = pipeline(list(X.columns), LinearSVC(dual=False))
        model = Pipeline([base.steps[0], ("map", Nystroem(n_components=300, random_state=SEED)), base.steps[1]])
        grid = {"map__gamma": [0.01, 0.03, 0.1], "clf__C": [0.1, 1, 10]}
    else:
        estimator, params = candidates()[name]
        model = pipeline(list(X.columns), estimator)
        grid = {f"clf__{k}": v for k, v in params.items()}
    search = RandomizedSearchCV(model, grid, n_iter=n_iter, cv=cv, scoring="average_precision",
                                random_state=SEED, n_jobs=-1, refit=False).fit(X, y)
    model.set_params(**search.best_params_)
    method = "decision_function" if hasattr(model, "decision_function") else "predict_proba"
    s = cross_val_predict(model, X, y, cv=cv, method=method, n_jobs=-1)
    if method == "predict_proba":
        p = np.clip(s[:, 1], 1e-6, 1 - 1e-6)
        s = np.log(p / (1 - p))
    trials = {}
    for kind in ("sigmoid", "isotonic"):
        oof = np.zeros(len(y))
        for tr, va in cv:
            cal = (LogisticRegression() if kind == "sigmoid" else IsotonicRegression(out_of_bounds="clip"))
            cal.fit(s[tr].reshape(-1, 1) if kind == "sigmoid" else s[tr], y[tr])
            oof[va] = Calibrated.apply(cal, kind, s[va])
        trials[kind] = (brier_score_loss(y, oof), oof)
    kind = min(trials, key=lambda k: trials[k][0])
    cal = LogisticRegression() if kind == "sigmoid" else IsotonicRegression(out_of_bounds="clip")
    cal.fit(s.reshape(-1, 1) if kind == "sigmoid" else s, y)
    model.fit(X, y)
    return Calibrated(model, cal, kind), trials[kind][1]


def main():
    tables = read()
    levels = levels_of(tables)
    info = tables["studentInfo"]
    out = {"registrations": len(info), "students": int(info.id_student.nunique()), "test_run": TEST_RUN, "stages": []}
    for stage, day in STAGES.items():
        df = cohort(tables, day)
        train, test = temporal_split(df)
        cols = features(day)
        Xtr, Xte = engineer(train[cols]), engineer(test[cols])
        ytr, yte = train.y.to_numpy(), test.y.to_numpy()
        fitted = {}
        for name in candidates():
            model, oof = fit(name, Xtr, ytr, train.id_student)
            t = metrics.best_threshold(ytr, oof)
            fitted[name] = (model, t, average_precision_score(ytr, oof), model.predict_proba(Xte)[:, 1])
            print(stage, name, round(roc_auc_score(yte, fitted[name][3]), 3), flush=True)
        chosen = max(fitted, key=lambda n: fitted[n][2])
        model, t, _, p = fitted[chosen]
        bundle = {"model": model, "model_name": chosen, "features": cols, "threshold": t, "levels": levels,
                  "background": train[cols].sample(50, random_state=SEED),
                  "reference": train[cols].sample(500, random_state=SEED)}
        joblib.dump(bundle, MODELS / f"oulad__{stage}.joblib", compress=3)
        sv = explain.shap_values(bundle, test[cols].sample(150, random_state=SEED))
        importance = pd.Series(np.abs(sv.values).mean(0), index=cols).sort_values(ascending=False)
        np.savez_compressed(RESULTS / f"oulad_{stage}.npz", y_test=yte,
                            **{f"test_{n}": f[3] for n, f in fitted.items()})
        out["stages"].append({
            "stage": stage, "selected": chosen, "n_train": len(train), "n_test": len(test),
            "test_rate": float(yte.mean()), "train_rate": float(ytr.mean()),
            "models": [{"model": n, "selected": n == chosen, **metrics.evaluate(yte, f[3], f[1])}
                       for n, f in fitted.items()],
            "capacity": metrics.capacity_table(yte, p), "shap_importance": importance.head(10).to_dict(),
            "fairness": metrics.group_report(yte, p, t, {"gender": test.gender.to_numpy(),
                                                         "disability": test.disability.to_numpy()})})
        (RESULTS / "oulad.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    from eduwarn.oulad import main as run  # so saved objects refer to eduwarn.oulad, not __main__
    run()
