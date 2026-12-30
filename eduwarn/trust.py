"""Can the explanations be trusted?  Run:  python -m eduwarn.trust

1. Faithfulness: if the factors SHAP names are replaced with typical values, the estimate should move far more
   than when the same number of random factors are replaced.
2. Stability: retrain on resampled data ten times; do the same factors come out on top?
"""
import json
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone

from . import explain, insights
from .config import engineer
from .data import ROOT
from .models import SEED

N_MODELS, TOP = 10, 3


def deletion_effect(bundle, rows, chosen, seed=SEED):
    """Mean absolute change in risk when `chosen` columns (one set per row) take values from typical students."""
    background = bundle["background"][bundle["features"]].astype(float).to_numpy()
    base = explain.predict(bundle, rows)
    X = rows[bundle["features"]].astype(float).to_numpy()
    changed = []
    for i in range(len(X)):
        block = np.repeat(X[i][None], len(background), 0)
        block[:, chosen[i]] = background[:, chosen[i]]
        changed.append(block)
    p = explain.predict(bundle, pd.DataFrame(np.vstack(changed), columns=bundle["features"]))
    return float(np.abs(p.reshape(len(X), -1).mean(1) - base).mean())


def resampled_models(dataset, stage, n=N_MODELS):
    """The same calibrated model type, refitted on bootstrap samples of the training data."""
    train, _, _ = insights.split(dataset)
    bundle = insights.bundle(dataset, stage)
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(train), len(train))
        model = clone(bundle["model"]).fit(engineer(train.iloc[i][bundle["features"]]), train.y.iloc[i])
        out.append({**bundle, "model": model})
    return out


def student_agreement(models, row):
    """For one student: in what share of retrained models is each factor in the top three?"""
    features = models[0]["features"]
    count = np.zeros(len(features))
    risks = []
    for m in models:
        values = explain.shap_values(m, row).values[0]
        count[np.argsort(-np.abs(values))[:TOP]] += 1
        risks.append(float(explain.predict(m, row)[0]))
    return dict(zip(features, count / len(models))), risks


def main():
    out = {}
    for stage in insights.stages("dropout"):
        _, test, _ = insights.split("dropout")
        bundle = insights.bundle("dropout", stage)
        z = np.load(ROOT / "results" / "insights_dropout.npz")
        shap_m = z[f"shap_{stage}"]
        rng = np.random.default_rng(SEED)
        pick = rng.choice(len(test), 150, replace=False)
        rows, k = test.iloc[pick], len(bundle["features"])
        top = [np.argsort(-np.abs(shap_m[i]))[:TOP] for i in pick]
        rand = [rng.choice(k, TOP, replace=False) for _ in pick]
        models = resampled_models("dropout", stage)
        sample = test.iloc[pick[:40]]
        values = [explain.shap_values(m, sample).values for m in models]
        ranks = [np.abs(v).mean(0) for v in values]
        rho = [spearmanr(ranks[a], ranks[b]).statistic for a in range(len(models)) for b in range(a + 1, len(models))]
        reference = [np.argsort(-np.abs(shap_m[i]))[:TOP] for i in pick[:40]]
        overlap = [len(set(reference[i]) & set(np.argsort(-np.abs(v[i]))[:TOP])) / TOP for v in values for i in range(40)]
        out[stage] = {"deletion_top": deletion_effect(bundle, rows, top),
                      "deletion_random": deletion_effect(bundle, rows, rand),
                      "global_rank_correlation": float(np.mean(rho)), "student_top3_overlap": float(np.mean(overlap))}
        joblib.dump([m["model"] for m in models], ROOT / "models" / f"resampled__{stage}.joblib", compress=3)
        print(stage, {a: round(b, 3) for a, b in out[stage].items()}, flush=True)
        (ROOT / "results" / "trust.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
