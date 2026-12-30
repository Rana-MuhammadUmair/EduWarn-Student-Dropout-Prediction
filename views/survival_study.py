import json
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from eduwarn import charts, oulad, survival
from eduwarn.data import ROOT

R = json.loads((ROOT / "results" / "survival.json").read_text())


@st.cache_data
def test_cohort(day):
    return oulad.temporal_split(oulad.cohort(oulad.read(), day))[1]


st.title("⏳ When is a student likely to leave?")
st.caption("Open University data. Information is frozen at the chosen day; the curve forecasts what comes after. "
           "Tested on course run 2014J, which was not used for training.")
day = st.radio("Forecast made on", survival.LANDMARKS, index=1, horizontal=True, format_func=lambda d: f"day {d}")
info, bundle = R[str(day)], joblib.load(ROOT / "models" / f"survival__{day}.joblib")
test = test_cohort(day)
curve = survival.curves(bundle, test)
a, b, c = st.columns(3)
a.metric("C-index", f"{info['c_index']:.2f}", help="Chance that of two students, the one who leaves first was ranked higher. 0.5 is guessing.")
gain = 1 - info["integrated_brier"] / info["integrated_brier_reference"]
b.metric("Error reduction over one shared curve", f"{gain:.0%}", help="Integrated Brier score against an average curve.")
c.metric("Students forecast", f"{len(test):,}")

ends = survival.horizons(day) + survival.WIDTH
idx = int(st.number_input("Test student row", 0, len(test) - 1, int(np.argsort(curve[:, -1])[len(test) // 10])))
fig = go.Figure()
fig.add_scatter(x=ends, y=curve.mean(0) * 100, name="average forecast", line=dict(color=charts.MUTED, dash="dash"))
fig.add_scatter(x=ends, y=[h["observed_retained"] * 100 for h in info["horizons"]], name="what really happened (all)",
                line=dict(color=charts.AQUA, width=2))
fig.add_scatter(x=ends, y=curve[idx] * 100, name="this student", mode="lines+markers", line=dict(color=charts.ORANGE, width=3))
fig.update_xaxes(title="course day")
fig.update_yaxes(title="probability still registered (%)", range=[0, 105])
st.plotly_chart(charts.style(fig, 430, "Retention forecast"), theme=None)
drops = -np.diff(np.concatenate([[1.0], curve[idx]]))
k = int(np.argmax(drops))
st.info(f"Highest-risk period for this student: days {survival.horizons(day)[k]} to {ends[k]} "
        f"({drops[k]:.0%} chance of leaving then). Contact before it starts.")

st.subheader("Where the whole cohort loses students")
observed = -np.diff(np.concatenate([[1.0], [h["observed_retained"] for h in info["horizons"]]])) * 100
predicted = -np.diff(np.concatenate([[1.0], curve.mean(0)])) * 100
bars = go.Figure()
for name, y, color in (("forecast", predicted, charts.BLUE), ("actual", observed, charts.ORANGE)):
    bars.add_bar(x=[f"{s} to {e}" for s, e in zip(survival.horizons(day), ends)], y=y, name=name, marker_color=color)
bars.update_xaxes(title="course days")
bars.update_yaxes(title="% of students leaving")
st.plotly_chart(charts.style(bars, 340), theme=None)
st.dataframe(pd.DataFrame(info["horizons"]).round(3), hide_index=True)
