
"""Shared look and data loading for the six-semester pages."""
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from . import charts, semesters
from .data import ROOT

COLORS = {"Graduate": charts.BLUE, "Dropout": charts.ORANGE, "Enrolled": charts.AQUA}
LABELS = {
    "sat_math": "SAT maths", "sat_verbal": "SAT verbal", "act_comp": "ACT score", "over_25": "Aged 25 or older",
    "us_citizen": "US citizen", "program": "Programme at entry", "institution_code": "University",
    "gpa_last": "GPA last semester", "gpa_cumulative": "Cumulative GPA", "gpa_mean": "Average semester GPA",
    "gpa_min": "Lowest semester GPA", "gpa_change": "GPA change since start", "credits_last": "Credits passed last semester",
    "credits_total": "Total credits passed", "credit_pass_rate": "Share of credits passed",
    "probation_terms": "Semesters on probation", "coop_terms": "Co-op semesters", "terms_missed": "Semesters skipped",
    "major_changes": "Programme changes", "courses": "Courses taken", "graded": "Graded courses",
    "failed": "Failed courses", "d_grades": "D grades", "withdrawn": "Course withdrawals",
    "incomplete": "Incomplete grades", "top_grades": "A grades", "repeats": "Repeated courses",
    "math_points": "Maths grade points", "science_points": "Science grade points",
    "english_points": "English grade points", "gpa_vs_peers": "GPA against peers", "lowest": "Lowest course grade",
    "summer_credits": "Summer credits", "courses_last": "Courses last semester",
    "failed_last": "Fails last semester", "withdrawn_last": "Withdrawals last semester",
    "gpa_vs_peers_last": "GPA against peers, last semester",
}
MODEL_COLUMNS = {"model": "Model", "accuracy": "Accuracy", "macro_f1": "Macro F1", "roc_auc_ovr": "ROC-AUC",
                 "alert_recall": "Dropouts caught", "alert_precision": "Correct alerts",
                 "dropout_ece": "Calibration error", "balanced_recall_enrolled": "Enrolled found (balanced)"}


def label(name):
    return LABELS.get(name, name.replace("_", " ").capitalize())


def style():
    st.markdown("""<style>
.block-container{padding-top:3.2rem;max-width:1320px}
.hero{border:1px solid #2c2c2f;border-radius:16px;padding:20px 26px;margin-bottom:18px;
      background:linear-gradient(110deg,#16273b 0%,#191919 62%)}
.hero h1{font-size:1.7rem;margin:0;padding:0;color:#efefef}.hero p{color:#b4b4b8;margin:6px 0 0}
.kpi{border:1px solid #2c2c2f;border-radius:14px;background:#191919;padding:14px 18px;height:100%}
.kpi span{color:#9c9c9c;font-size:.82rem}.kpi b{display:block;font-size:1.85rem;line-height:1.25}
.kpi small{color:#9c9c9c}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px}
[data-testid="stMetric"]{background:#191919;border:1px solid #2c2c2f;border-radius:12px;padding:14px 18px}
</style>""", unsafe_allow_html=True)


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def cards(items):
    """items: (label, value, note, colour or None)"""
    for column, (name, value, note, color) in zip(st.columns(len(items)), items):
        dot = f'<i class="dot" style="background:{color}"></i>' if color else ""
        column.markdown(f'<div class="kpi"><span>{dot}{name}</span><b>{value}</b><small>{note}</small></div>',
                        unsafe_allow_html=True)
    st.write("")


def chart(fig):
    st.plotly_chart(fig, theme=None, config={"displaylogo": False})


@st.cache_data
def results(suffix=""):
    return json.loads((ROOT / "results" / f"semesters{suffix}.json").read_text())


@st.cache_resource
def models(suffix=""):
    return joblib.load(ROOT / "models" / f"semesters{suffix}__all.joblib")


@st.cache_data(show_spinner="Loading student records...")
def records(suffix=""):
    return semesters.load(ROOT / "data" / "own_records.csv" if suffix else None)


def source():
    """Sidebar choice between the bundled records and the user's own, when both exist."""
    if not (ROOT / "results" / "semesters_own.json").exists():
        return ""
    return "_own" if st.sidebar.radio("Records", ["MIDFIELD", "Own records"]) == "Own records" else ""


def stage_picker(R, key="stage"):
    options = [s["semester"] for s in R["stages"]]
    k = st.select_slider("Information available up to", options, st.session_state.get("semester", 2), key=key,
                         format_func=lambda s: f"Semester {s}" if s else "Admission")
    st.session_state["semester"] = k
    return k


@st.cache_data(show_spinner="Scoring students...")
def scored(suffix, k):
    """Held-out students still attending at the end of semester k, with outcome probabilities."""
    bundle = models(suffix)
    snap = semesters.snapshot(records(suffix), k)
    test = snap[snap.student_id.isin(bundle["test_ids"])].reset_index(drop=True)

    stage = bundle["stages"][k]
    model = stage["model"]
    features = stage["features"]

    # Preserve the trained feature order; skip XGBoost's incompatible
    # feature-name validation for this legacy serialized model.
    p = model.predict_proba(
        test[features],
        validate_features=False
    )

    return test.assign(p_graduate=p[:, 0], p_dropout=p[:, 1], p_enrolled=p[:, 2])


def tier(p, threshold):
    return np.where(p >= max(0.7, threshold), "High", np.where(p >= threshold, "Watch", "Low"))


def actions(history):
    """Plain support suggestions triggered by facts in the record (rules written by us, not learned)."""
    last = history.iloc[-1]
    out = []
    if history.get("failed", pd.Series([0])).sum():
        out.append(("Tutoring", f"{int(history.failed.sum())} failed course(s) so far."))
    if history.get("withdrawn", pd.Series([0])).sum() >= 2:
        out.append(("Advising meeting", f"{int(history.withdrawn.sum())} course withdrawals."))
    if last.gpa < 2.0:
        out.append(("Academic support plan", f"Last semester GPA was {last.gpa:.2f}."))
    if last.credits_earned < 12:
        out.append(("Course load review", f"{last.credits_earned:.0f} credits passed last semester."))
    if last.term_gap:
        out.append(("Re-engagement check-in", f"{int(last.term_gap)} regular semester(s) skipped."))
    return out
