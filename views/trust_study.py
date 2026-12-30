import json
import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from eduwarn import charts, insights, trust
from eduwarn.config import pretty
from eduwarn.data import ROOT

R = json.loads((ROOT / "results" / "trust.json").read_text())
st.title("🔍 Can you trust the explanation?")
stage = st.radio("Prediction date", list(R), horizontal=True, format_func=lambda s: s.replace("_", " ").title())
info = R[stage]
a, b, c = st.columns(3)
a.metric("Faithfulness ratio", f"{info['deletion_top'] / info['deletion_random']:.1f}×",
         help="How much more the estimate moves when the named factors are removed, compared with random factors.")
b.metric("Top-3 factors that survive retraining", f"{info['student_top3_overlap']:.0%}")
c.metric("Overall ranking agreement", f"{info['global_rank_correlation']:.2f}", help="Spearman correlation, 1 = identical.")

fig = go.Figure(go.Bar(x=["factors SHAP names", "random factors"],
                       y=[info["deletion_top"] * 100, info["deletion_random"] * 100],
                       marker=dict(color=[charts.ORANGE, charts.GREY], cornerradius=4)))
fig.update_yaxes(title="average change in risk, points")
st.plotly_chart(charts.style(fig, 320, "Replace three factors with typical values", legend=False), theme=None)

st.subheader("Check one student")
_, test, _ = insights.split("dropout")
bundle = insights.bundle("dropout", stage)
idx = int(st.number_input("Held-out row", 0, len(test) - 1, 0))
models = [{**bundle, "model": m} for m in joblib.load(ROOT / "models" / f"resampled__{stage}.joblib")]
share, risks = trust.student_agreement(models, test.iloc[[idx]])
st.write(f"Across {len(models)} retrained models this student's risk ranges from **{min(risks):.0%}** to **{max(risks):.0%}**.")
top = pd.Series(share).sort_values(ascending=False).head(6)
top = top[top > 0]
table = pd.DataFrame({"factor": [pretty(f) for f in top.index], "in top 3": [f"{v:.0%}" for v in top],
                      "reliability": ["stable" if v >= 0.8 else "sometimes" if v >= 0.5 else "do not rely on it" for v in top]})
st.dataframe(table, hide_index=True)
st.caption("A stable explanation can still be wrong about causes. This checks the model, not the real world.")
