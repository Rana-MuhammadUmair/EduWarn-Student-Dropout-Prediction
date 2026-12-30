import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app
from eduwarn import config, explain, insights, metrics
from eduwarn.data import LOADERS, ROOT

MODELS = sorted(p for p in (ROOT / "models").glob("*__*.joblib") if not p.stem.startswith(("survival", "resampled", "semesters")))


@pytest.mark.parametrize("dataset", list(LOADERS))
def test_no_leakage_or_sensitive_inputs(dataset):
    df, _ = LOADERS[dataset]()
    fam = config.family(dataset)
    banned = set(config.SENSITIVE[fam]) | set(config.TIMING_RISK[fam]) | {"y", "outcome", "g3"}
    previous = set()
    for stage in config.STAGES[fam]:
        cols = set(config.stage_features(dataset, stage, df.columns))
        assert not cols & banned
        assert previous <= cols
        previous = cols


def test_earliest_stages_have_no_future_grades():
    assert not any("sem" in c for c in config.STAGES["dropout"]["enrollment"])
    assert not any("2nd_sem" in c for c in config.STAGES["dropout"]["semester_1"])
    assert not {"g1", "g2"} & set(config.STAGES["school"]["start"])
    assert "g2" not in config.STAGES["school"]["period_1"]


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.stem)
def test_probabilities_and_shap_add_up(path):
    b = joblib.load(path)
    rows = b["reference"].head(2)
    p = explain.predict(b, rows)
    assert ((p >= 0) & (p <= 1)).all()
    sv = explain.shap_values(b, rows)
    assert np.allclose(sv.base_values + sv.values.sum(1), p, atol=1e-6)


def test_counterfactuals_change_only_actionable_fields():
    b = joblib.load(ROOT / "models" / "dropout__semester_2.joblib")
    rows = b["reference"]
    risky = rows[explain.predict(b, rows) >= b["threshold"]].head(5)
    for _, row in risky.iterrows():
        for cf in explain.counterfactuals(b, row.astype(float)):
            assert set(cf["changes"]) <= set(config.ACTIONABLE)
            assert cf["new_risk"] < b["threshold"]


def test_psi_and_conformal():
    x = np.arange(1000)
    assert metrics.psi(x, x) < 1e-9
    assert metrics.psi(x, x + 500) > 0.2
    q = {0: 0.5, 1: 0.5}
    assert metrics.conformal_set(0.9, q) == [1] and metrics.conformal_set(0.1, q) == [0]


def test_api():
    client = TestClient(app)
    b = joblib.load(ROOT / "models" / "dropout__enrollment.joblib")
    student = b["reference"].iloc[0].to_dict()
    ok = client.post("/predict/dropout/enrollment", json={"features": student})
    assert ok.status_code == 200 and 0 <= ok.json()["risk"] <= 1
    leak = client.post("/predict/dropout/enrollment", json={"features": {**student, "curricular_units_1st_sem_grade": 12}})
    assert leak.status_code == 422
    assert client.post("/predict/nope/x", json={"features": {}}).status_code == 404


def test_shap_cache_matches_models():
    for dataset in LOADERS:
        z = np.load(ROOT / "results" / f"insights_{dataset}.npz")
        for stage in insights.stages(dataset):
            assert np.allclose(z[f"base_{stage}"] + z[f"shap_{stage}"].sum(1), z[f"risk_{stage}"], atol=1e-5)


def test_planner_targeting_and_neighbours():
    risk = np.array([0.9, 0.1, 0.5, 0.2])
    plan = insights.intervention_plan(risk, 2, 0.5)
    assert plan["at_capacity"][0] == pytest.approx(0.7) and plan["at_capacity"][0] > plan["at_capacity"][1]
    near, _ = insights.similar_students(np.arange(10.0).reshape(-1, 1), 0, 3)
    assert list(near) == [1, 2, 3]


def test_group_thresholds_and_advisor_pdf():
    table, target = insights.fair_thresholds("dropout", "semester_1", "scholarship_holder")
    assert 0 < target <= 1 and set(table.policy) == {"one threshold", "group thresholds"}
    pdf = insights.advisor_report("t", 0.6, 0.3, [("a", 0.2), ("b", -0.1)], ["goal"])
    assert pdf.startswith(b"%PDF")


def test_oulad_uses_no_future_information_and_no_shared_students():
    from eduwarn import oulad
    tables = oulad.read()
    before = oulad.cohort(tables, 30)
    changed = dict(tables)
    work = tables["studentAssessment"].copy()
    work.loc[work.date_submitted > 30, "score"] = 0  # alter the future only
    changed["studentAssessment"] = work
    after = oulad.cohort(changed, 30)
    assert before[oulad.features(30)].equals(after[oulad.features(30)])
    assert not (before.date_unregistration <= 30).any()
    train, test = oulad.temporal_split(before)
    assert not set(train.id_student) & set(test.id_student)
    assert oulad.TEST_RUN not in set(train.code_presentation)


def test_survival_curves_fall_and_use_only_past_information():
    from eduwarn import oulad, survival
    b = joblib.load(ROOT / "models" / "survival__30.joblib")
    students = oulad.cohort(oulad.read(), 30).head(50)
    s = survival.curves(b, students)
    assert ((s >= 0) & (s <= 1)).all() and (np.diff(s, axis=1) <= 1e-12).all()
    assert not {"date_unregistration", "final_result"} & set(b["features"])
    pp = survival.person_period(students, b["features"], 30)
    assert pp.groupby("student").event.sum().max() <= students.groupby("id_student").size().max()


def test_c_index_and_deletion_check():
    from eduwarn import survival, trust
    time, event = np.array([1, 2, 3]), np.array([True, True, False])
    assert survival.c_index(np.array([0.9, 0.5, 0.1]), time, event) == 1.0
    assert survival.c_index(np.array([0.1, 0.5, 0.9]), time, event) == 0.0
    b = joblib.load(ROOT / "models" / "dropout__semester_1.joblib")
    rows = b["reference"].head(5)
    assert trust.deletion_effect(b, rows, [[] for _ in range(5)]) == pytest.approx(0, abs=1e-9)


def test_semester_data_and_snapshots():
    from eduwarn import semesters
    data = semesters.load()
    assert data.student_id.nunique() >= 10000 and data.semester.max() == 6
    assert set(data.outcome) == {"Graduate", "Enrolled", "Dropout"}
    assert data.student_id.str.startswith("MCID").all()
    assert (data.semester == data.groupby("student_id").cumcount() + 1).all()
    before = semesters.snapshot(data, 2)
    future = data.copy()
    future.loc[future.semester > 2, ["gpa", "credits_earned", "failed", "withdrawn", "summer_credits"]] = 0
    assert before.equals(semesters.snapshot(future, 2))
    assert not {"sex", "race", "outcome", "y", "student_id"} & set(semesters.feature_names(before))


def test_semester_loader_rejects_bad_files(tmp_path):
    from eduwarn import semesters
    good = semesters.load().head(20).drop(columns="institution_code")
    good.to_csv(tmp_path / "x.csv", index=False)
    assert len(semesters.load(tmp_path / "x.csv")) == 20
    for bad in (good.drop(columns="gpa"), good.assign(outcome="Unknown"), pd.concat([good, good])):
        bad.to_csv(tmp_path / "x.csv", index=False)
        with pytest.raises(ValueError):
            semesters.load(tmp_path / "x.csv")


@pytest.mark.parametrize("view", ["dashboard", "student", "evaluation", "fairness", "data_methods", "early_warning",
                                  "oulad_study", "survival_study", "trust_study"])
def test_dashboard_page_opens(view):
    from streamlit.testing.v1 import AppTest
    page = AppTest.from_file(str(ROOT / "views" / f"{view}.py"), default_timeout=300).run()
    assert not page.exception
