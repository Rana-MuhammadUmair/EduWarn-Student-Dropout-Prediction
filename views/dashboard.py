import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from eduwarn import charts, ui
from eduwarn.semesters import CLASSES

suffix = ui.source()
R, data = ui.results(suffix), ui.records(suffix)
ui.hero("Student success dashboard",
        "Who is likely to graduate, still be enrolled or drop out, six years after entry, updated every semester.")
share = {c: R["outcomes"].get(c, 0) / R["students"] for c in CLASSES}
ui.cards([("Real students" if not suffix else "Students", f"{R['students']:,}", f"{R['records']:,} semester records", None),
          *[(c, f"{share[c]:.0%}", f"{R['outcomes'].get(c, 0):,} students", ui.COLORS[c]) for c in CLASSES]])

k = ui.stage_picker(R)
info = R["stages"][k]
model = next(m for m in info["models"] if m["selected"])
watch = ui.scored(suffix, k)
threshold = model["alert_threshold"]
watch = watch.assign(tier=ui.tier(watch.p_dropout, threshold))
ui.cards([("Test students at this point", f"{len(watch):,}", "not used for training", None),
          ("Accuracy", f"{model['accuracy']:.0%}", f"{info['selected']}, three outcomes", None),
          ("Dropouts caught", f"{model['alert_recall']:.0%}", "by the alert list", None),
          ("Alerts that are correct", f"{model['alert_precision']:.0%}", f"alert level {threshold:.0%}", None)])

left, right = st.columns(2)
with left:
    stages = [s["semester"] for s in R["stages"]]
    best = [next(m for m in s["models"] if m["selected"]) for s in R["stages"]]
    fig = go.Figure()
    for key, name, color in (("accuracy", "Accuracy", charts.BLUE), ("alert_recall", "Dropouts caught", charts.ORANGE),
                             ("alert_precision", "Correct alerts", charts.AQUA)):
        fig.add_scatter(x=stages, y=[m[key] * 100 for m in best], name=name, mode="lines+markers",
                        line=dict(color=color, width=3))
    fig.update_xaxes(title="after semester (0 = admission)", dtick=1)
    fig.update_yaxes(title="%", range=[30, 100])
    ui.chart(charts.style(fig, 360, "How predictions change with more semesters"))
with right:
    fig = go.Figure()
    for c, column in zip(CLASSES, ["p_graduate", "p_dropout", "p_enrolled"]):
        actual = watch[watch.outcome == c]
        fig.add_bar(x=["Low", "Watch", "High"], name=c, marker_color=ui.COLORS[c],
                    y=[int((actual.tier == t).sum()) for t in ["Low", "Watch", "High"]])
    fig.update_layout(barmode="stack", bargap=0.45)
    fig.update_xaxes(title="dropout risk tier")
    fig.update_yaxes(title="test students")
    ui.chart(charts.style(fig, 360, "Actual outcomes inside each risk tier"))

st.subheader("Watch list")
a, b, c = st.columns(3)
tiers = a.multiselect("Risk tier", ["High", "Watch", "Low"], ["High", "Watch"])
unis = b.multiselect("University", sorted(watch.institution.astype(str).unique()))
find = c.text_input("Find student ID")
view = watch[watch.tier.isin(tiers)]
if unis:
    view = view[view.institution.astype(str).isin(unis)]
if find:
    view = view[view.student_id.str.contains(find.strip(), case=False, regex=False)]
view = view.sort_values("p_dropout", ascending=False)
columns = ["student_id", "tier", "p_dropout", "p_graduate", "p_enrolled", *[x for x in ["gpa_cumulative", "failed", "credits_total"] if x in view]]
table = view[columns].copy()
for x in ["p_dropout", "p_graduate", "p_enrolled"]:
    table[x] *= 100
bar = lambda name, color: st.column_config.ProgressColumn(name, min_value=0, max_value=100, format="%.0f%%", color=color)
if "gpa_cumulative" in table:
    table["gpa_cumulative"] = table.gpa_cumulative.map(lambda g: "no grades" if pd.isna(g) else f"{g:.2f}")
st.caption(f"{len(view):,} students match. The table shows the 200 with the highest dropout risk.")
st.dataframe(table.head(200), hide_index=True, column_config={
    "student_id": "Student", "tier": "Tier", "p_dropout": bar("Dropout", "orange"), "p_graduate": bar("Graduate", "blue"),
    "p_enrolled": bar("Enrolled", "green"), "gpa_cumulative": "GPA",
    "failed": "Fails", "credits_total": "Credits"})
st.download_button("Download this list (CSV)", table.to_csv(index=False), "watch_list.csv", icon=":material/download:")
