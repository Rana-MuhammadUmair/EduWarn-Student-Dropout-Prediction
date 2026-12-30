import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from eduwarn import charts, explain, oulad
from eduwarn.config import pretty
from eduwarn.data import ROOT

R = json.loads((ROOT / "results" / "oulad.json").read_text())


@st.cache_data
def test_cohort(day):
    return oulad.temporal_split(oulad.cohort(oulad.read(), day))[1]


st.title("Large study: Open University (OULAD)")
a, b, c = st.columns(3)
a.metric("Course registrations", f"{R['registrations']:,}")
b.metric("Different students", f"{R['students']:,}")
c.metric("Tested on course run", R["test_run"], help="Not used in training.")
stage = st.radio("Prediction date", list(oulad.STAGES), horizontal=True, format_func=lambda s: s.replace("_", " "))
info = next(s for s in R["stages"] if s["stage"] == stage)
st.caption(f"Predicting withdrawal among students still registered. {info['n_train']:,} training rows, "
           f"{info['n_test']:,} test rows. Selected model: {info['selected']}.")
st.dataframe(pd.DataFrame(info["models"]).round(3), hide_index=True)
z = np.load(ROOT / "results" / f"oulad_{stage}.npz")
probs = {m["model"]: z[f"test_{m['model']}"] for m in info["models"]}
for col, fig in zip(st.columns(3), charts.performance(z["y_test"], probs)):
    col.plotly_chart(fig, theme=None)

st.subheader("Explain one student")
bundle = joblib.load(ROOT / "models" / f"oulad__{stage}.joblib")
test = test_cohort(oulad.STAGES[stage])
idx = int(st.number_input("Test row", 0, len(test) - 1, 0))
row = test.iloc[[idx]]
risk = float(explain.predict(bundle, row)[0])
left, right = st.columns([1, 2])
left.plotly_chart(charts.gauge(risk, bundle["threshold"]), theme=None)
values = explain.shap_values(bundle, row).values[0]
right.plotly_chart(charts.contributions([pretty(f) for f in bundle["features"]], values), theme=None)
