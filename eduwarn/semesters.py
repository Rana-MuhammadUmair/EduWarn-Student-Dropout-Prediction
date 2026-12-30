"""Six-semester, three-outcome study on REAL student records: Graduate / Enrolled / Dropout.

    python -m eduwarn.semesters                     # MIDFIELD sample: three US universities
    python -m eduwarn.semesters --data records.csv  # your own anonymised records (same columns)

The data and the outcome definitions are described in data/SOURCES.md and scripts/prepare_midfield.py.
Sex and race are never model inputs; they are used only to audit fairness.
"""
import argparse
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from . import metrics
from .data import DATA, ROOT, load_dropout
from .config import stage_features, engineer
from .models import SEED, pipeline

CLASSES = ["Graduate", "Dropout", "Enrolled"]  # index 1 = Dropout, so binary tools explain dropout risk
MIDFIELD = DATA / "midfield"
N_SEMESTERS = 6
STATIC = ["institution_code", "program", "sat_math", "sat_verbal", "act_comp", "over_25", "us_citizen"]
AUDIT = ["sex", "race"]
SEMESTER_COLS = ["term_gap", "major", "gpa", "gpa_cumul", "credits_attempted", "credits_earned", "probation", "coop"]
REQUIRED = ["student_id", "intake_year", "institution", *STATIC[1:], "semester", *SEMESTER_COLS, "outcome"]
# Optional per-term summaries of individual course grades (built from the MIDFIELD course table)
COUNT_COLS = ["courses", "graded", "failed", "d_grades", "withdrawn", "incomplete", "top_grades", "repeats"]
MEAN_COLS = ["math_points", "science_points", "english_points", "gpa_vs_peers"]
COURSE_COLS = [*COUNT_COLS, *MEAN_COLS, "lowest", "summer_credits"]
MAY_BE_BLANK = ["sat_math", "sat_verbal", "act_comp", "gpa", "gpa_cumul"]


def load(path=None) -> pd.DataFrame:
    """One row per student per semester attended."""
    if path is None:
        data = pd.read_csv(MIDFIELD / "students.csv.gz").merge(pd.read_csv(MIDFIELD / "semesters.csv.gz"),
                                                              on="student_id")
        data = data.merge(pd.read_csv(MIDFIELD / "courses.csv.gz"), on=["student_id", "semester"], how="left")
    else:
        data = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in data]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if data[[c for c in REQUIRED if c not in MAY_BE_BLANK]].isna().any().any():
        raise ValueError("Blank values in required columns.")
    if not set(data.outcome) <= set(CLASSES):
        raise ValueError(f"outcome must be one of {CLASSES}")
    if data.duplicated(["student_id", "semester"]).any():
        raise ValueError("A student has two rows for the same semester.")
    data["institution_code"] = data.institution.astype("category").cat.codes
    return data.sort_values(["student_id", "semester"]).reset_index(drop=True)


def snapshot(data: pd.DataFrame, k: int) -> pd.DataFrame:
    """What is known at the end of semester k (0 = at admission), for students still attending then."""
    keep = ["intake_year", "institution", *STATIC, *[c for c in AUDIT if c in data], "outcome"]
    students = data.drop_duplicates("student_id").set_index("student_id")[keep]
    if k:
        past = data[data.semester <= k]
        present = past[past.semester == k].set_index("student_id")
        g = past.groupby("student_id")
        extra = pd.DataFrame({
            "gpa_last": present.gpa, "gpa_cumulative": present.gpa_cumul, "gpa_mean": g.gpa.mean(),
            "gpa_min": g.gpa.min(), "gpa_change": g.gpa.last() - g.gpa.first(),
            "credits_last": present.credits_earned, "credits_total": g.credits_earned.sum(),
            "credit_pass_rate": g.credits_earned.sum() / g.credits_attempted.sum(),
            "probation_terms": g.probation.sum(), "coop_terms": g.coop.sum(), "terms_missed": present.term_gap,
            "major_changes": g.major.nunique() - 1,
        }).loc[present.index]
        if all(c in past for c in COURSE_COLS):
            courses = g[COUNT_COLS].sum().join(g[MEAN_COLS].mean()).join(g.lowest.min()).join(g.summer_credits.max())
            latest = present[["courses", "failed", "withdrawn", "gpa_vs_peers"]].add_suffix("_last")
            extra = extra.join(courses).join(latest)
        students = students.loc[present.index].join(extra)
    students["y"] = students.outcome.map(CLASSES.index)
    return students.reset_index()


def feature_names(frame):
    drop = ("student_id", "intake_year", "institution", "outcome", "y", *AUDIT)
    return [c for c in frame.columns if c not in drop]


def impute():
    return SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)


def xgb():
    # settings compared by cross-validation on training students only
    return XGBClassifier(n_estimators=600, max_depth=5, learning_rate=0.025, min_child_weight=10, subsample=0.8,
                         colsample_bytree=0.7, random_state=SEED, n_jobs=2)


def candidates():
    return {
        "Logistic Regression": make_pipeline(impute(), StandardScaler(), LogisticRegression(max_iter=3000)),
        "SVM": CalibratedClassifierCV(make_pipeline(impute(), StandardScaler(),
                                                    Nystroem(n_components=200, random_state=SEED),
                                                    LinearSVC(C=1, dual=False)), cv=3),
        "Random Forest": make_pipeline(impute(), RandomForestClassifier(
            n_estimators=150, min_samples_leaf=25, random_state=SEED, n_jobs=2)),
        "XGBoost": xgb(),
    }


def scores(y, p):
    pred = p.argmax(1)
    out = {"accuracy": float((pred == y).mean()),
           "macro_precision": precision_score(y, pred, average="macro", zero_division=0),
           "macro_recall": recall_score(y, pred, average="macro"), "macro_f1": f1_score(y, pred, average="macro"),
           "roc_auc_ovr": roc_auc_score(y, p, multi_class="ovr", average="macro"), "log_loss": log_loss(y, p),
           "dropout_ece": metrics.ece((y == 1).astype(int), p[:, 1])}
    for i, c in enumerate(CLASSES):
        out[f"recall_{c.lower()}"] = float((pred[y == i] == i).mean())
    return out


def balance_weights(y, p):
    """Weights that stop the smallest class being ignored. Chosen on out-of-fold training predictions only;
    the probabilities themselves stay unchanged."""
    prior = np.bincount(y, minlength=len(CLASSES)) / len(y)
    options = [prior ** -a for a in np.linspace(0, 1, 21)]
    return max(options, key=lambda w: f1_score(y, (p * w).argmax(1), average="macro"))


def compare(Xtr, ytr, Xte, yte):
    """Select by cross-validated log loss on training data; report every model on the test data."""
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    fitted, rows = {}, []
    for name, model in candidates().items():
        oof = cross_val_predict(model, Xtr, ytr, cv=cv, method="predict_proba")
        cv_loss = log_loss(ytr, oof)
        threshold = metrics.best_threshold((ytr == 1).astype(int).to_numpy(), oof[:, 1])
        model.fit(Xtr, ytr)
        fitted[name] = (cv_loss, model)
        p = model.predict_proba(Xte)
        flag, truth = p[:, 1] >= threshold, yte == 1
        weights = balance_weights(np.asarray(ytr), oof)
        even = (p * weights).argmax(1)
        rows.append({"model": name, "cv_log_loss": cv_loss, **scores(yte, p), "alert_threshold": threshold,
                     "alert_recall": recall_score(truth, flag), "alert_precision": precision_score(truth, flag, zero_division=0),
                     "alert_f1": f1_score(truth, flag), "dropout_auc": roc_auc_score(truth, p[:, 1]),
                     "balanced_accuracy": float((even == yte).mean()),
                     "balanced_macro_f1": f1_score(yte, even, average="macro"),
                     **{f"balanced_recall_{c.lower()}": float((even[yte == i] == i).mean())
                        for i, c in enumerate(CLASSES)},
                     "weights": weights.tolist()})
    chosen = min(fitted, key=lambda n: fitted[n][0])
    for r in rows:
        r["selected"] = r["model"] == chosen
    return chosen, fitted[chosen][1], rows


def gpa_forecaster(data, train_ids, test_ids, k):
    """Next-semester GPA with a calibrated 80% range (conformalised quantile regression)."""
    now = snapshot(data, k)
    target = data[data.semester == k + 1].set_index("student_id").gpa.dropna()
    now = now[now.student_id.isin(target.index) & now.gpa_last.notna()]
    train, test = now[now.student_id.isin(train_ids)], now[now.student_id.isin(test_ids)]
    fit, calib = train_test_split(train, test_size=0.25, random_state=SEED)
    cols = feature_names(now)
    models = {q: HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=150, learning_rate=0.05,
                                               max_depth=3, random_state=SEED).fit(fit[cols], target[fit.student_id])
              for q in (0.1, 0.5, 0.9)}
    y_cal = target[calib.student_id].to_numpy()
    miss = np.maximum(models[0.1].predict(calib[cols]) - y_cal, y_cal - models[0.9].predict(calib[cols]))
    widen = float(np.quantile(miss, min(1, 0.8 * (1 + 1 / len(miss)))))
    y = target[test.student_id].to_numpy()
    low = models[0.1].predict(test[cols]) - widen
    high = models[0.9].predict(test[cols]) + widen
    report = {"after_semester": k, "mae": float(np.abs(models[0.5].predict(test[cols]) - y).mean()),
              "mae_same_as_last": float(np.abs(test.gpa_last - y).mean()),
              "coverage_80": float(((y >= low) & (y <= high)).mean()), "mean_width": float((high - low).mean())}
    return {"models": models, "widen": widen, "features": cols}, report


def forecast(bundle, row):
    q = {k: float(m.predict(row[bundle["features"]])[0]) for k, m in bundle["models"].items()}
    low, high = q[0.1] - bundle["widen"], q[0.9] + bundle["widen"]
    return max(0, min(low, q[0.5])), min(4, max(0, q[0.5])), min(4, max(high, q[0.5]))


def uci_three_class():
    """The same three outcomes on REAL data (UCI), at its three prediction dates."""
    df, _ = load_dropout()
    y = df.outcome.map(CLASSES.index).to_numpy()
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=SEED)
    out = []
    for stage in ("enrollment", "semester_1", "semester_2"):
        X = engineer(df[stage_features("dropout", stage, df.columns)])
        model = pipeline(list(X.columns), XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                                        subsample=0.8, random_state=SEED, n_jobs=2))
        model.fit(X.iloc[tr], y[tr])
        p = model.predict_proba(X.iloc[te])
        out.append({"stage": stage, **scores(y[te], p), "confusion": confusion_matrix(y[te], p.argmax(1)).tolist()})
    return out


def fairness(test, flag):
    """Dropout alerts per group. These attributes are NOT model inputs."""
    rows = []
    for attribute in AUDIT:
        if attribute not in test:
            continue
        for group, part in test.groupby(attribute):
            truth, alert = (part.y == 1).to_numpy(), flag[part.index]
            if len(part) >= 100:
                rows.append({"attribute": attribute, "group": group, "students": len(part),
                             "dropout_rate": float(truth.mean()), "recall": float(alert[truth].mean()),
                             "false_alarm_rate": float(alert[~truth].mean())})
    return rows


def harder_tests(data, k=2, cutoff=2003):
    """Two tests closer to real use: predict later intakes, and predict a university never seen."""
    snap = snapshot(data, k)
    cols = feature_names(snap)
    splits = [(f"Train on intakes up to {cutoff}, test on later intakes",
               snap.intake_year <= cutoff, snap.intake_year > cutoff)]
    for name in sorted(snap.institution.unique()):
        splits.append((f"Train on other universities, test on university {name}",
                       snap.institution != name, snap.institution == name))
    out = []
    for label, train, test in splits:
        if train.sum() < 500 or test.sum() < 500 or snap[train].y.nunique() < 3 or snap[test].y.nunique() < 3:
            continue
        columns = [c for c in cols if not (label.startswith("Train on other") and c == "institution_code")]
        model = xgb().fit(snap[train][columns], snap[train].y)
        out.append({"test": label, "after_semester": k, "n_train": int(train.sum()), "n_test": int(test.sum()),
                    **scores(snap[test].y.to_numpy(), model.predict_proba(snap[test][columns]))})
    return out


def main(path=None):
    data = load(path)
    base = snapshot(data, 0)
    train_ids, test_ids = train_test_split(base.student_id, test_size=0.2, stratify=base.y, random_state=SEED)
    train_ids, test_ids = set(train_ids), set(test_ids)
    out = {"own_data": path is not None, "students": len(base), "records": len(data),
           "outcomes": base.outcome.value_counts().to_dict(), "stages": [], "gpa": []}
    bundle = {"test_ids": sorted(test_ids), "stages": {}, "gpa": {}}
    last = min(N_SEMESTERS, int(data.semester.max()))
    for k in range(last + 1):
        snap = snapshot(data, k)
        cols = feature_names(snap)
        train = snap[snap.student_id.isin(train_ids)]
        test = snap[snap.student_id.isin(test_ids)].reset_index(drop=True)
        chosen, model, rows = compare(train[cols], train.y, test[cols], test.y.to_numpy())
        p = model.predict_proba(test[cols])
        best = next(r for r in rows if r["selected"])
        threshold, weights = best["alert_threshold"], np.array(best["weights"])
        out["stages"].append({"semester": k, "selected": chosen, "n_train": len(train), "n_test": len(test),
                              "models": rows, "confusion": confusion_matrix(test.y, (p * weights).argmax(1)).tolist(),
                              "fairness": fairness(test, p[:, 1] >= threshold)})
        bundle["stages"][k] = {"model": model, "model_name": chosen, "features": cols, "threshold": threshold,
                               "background": train[cols].sample(50, random_state=SEED)}
        if 0 < k < last:
            bundle["gpa"][k], report = gpa_forecaster(data, train_ids, test_ids, k)
            out["gpa"].append(report)
        print(k, chosen, len(train), len(test), round(best["accuracy"], 3), round(best["macro_f1"], 3),
              round(best["roc_auc_ovr"], 3), round(best["alert_recall"], 3), round(best["alert_precision"], 3),
              flush=True)
    out["harder_tests"] = harder_tests(data)
    out["uci"] = uci_three_class()
    suffix = "" if path is None else "_own"
    joblib.dump(bundle, ROOT / "models" / f"semesters{suffix}__all.joblib", compress=3)
    (ROOT / "results" / f"semesters{suffix}.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="CSV of your own anonymised semester records")
    main(ap.parse_args().data)
