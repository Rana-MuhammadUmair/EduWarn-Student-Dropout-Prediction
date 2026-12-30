import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from eduwarn import charts, ui
from eduwarn.semesters import CLASSES

suffix = ui.source()
R = ui.results(suffix)
ui.hero("Model evaluation", "Four algorithms compared on students that none of them saw during training.")
k = ui.stage_picker(R)
info = R["stages"][k]
table = pd.DataFrame(info["models"])
table = table.assign(**{"In use": table.selected.map({True: "✔", False: ""})})[["In use", *ui.MODEL_COLUMNS]]
st.dataframe(table.rename(columns=ui.MODEL_COLUMNS).round(3), hide_index=True)
st.caption("The model in use is chosen by cross-validation on training students, before looking at test results.")

left, right = st.columns([2, 3])
with left:
    cm = np.array(info["confusion"])
    share = cm / cm.sum(1, keepdims=True)
    fig = go.Figure(go.Heatmap(z=share[::-1], x=CLASSES, y=CLASSES[::-1], text=cm[::-1], texttemplate="%{text:,}",
                               colorscale=[[0, "#15304d"], [1, "#338ced"]], showscale=False, zmin=0, zmax=1))
    fig.update_xaxes(title="predicted (balanced rule)")
    fig.update_yaxes(title="actual")
    ui.chart(charts.style(fig, 390, "Where predictions land", legend=False))
with right:
    fig = go.Figure()
    for name, color in zip([m["model"] for m in info["models"]], charts.SERIES):
        fig.add_scatter(x=[s["semester"] for s in R["stages"]], name=name, mode="lines+markers",
                        line=dict(color=color, width=2),
                        y=[next(m for m in s["models"] if m["model"] == name)["roc_auc_ovr"] for s in R["stages"]])
    fig.update_xaxes(title="after semester (0 = admission)", dtick=1)
    fig.update_yaxes(title="ROC-AUC")
    ui.chart(charts.style(fig, 390, "All four models over time"))

st.subheader("Harder tests")
st.caption("Predicting later intakes, and a university the model never saw.")
hard = pd.DataFrame(R["harder_tests"])[["test", "after_semester", "n_test", "accuracy", "macro_f1", "roc_auc_ovr"]]
st.dataframe(hard.round(3).rename(columns={"test": "Test", "after_semester": "After semester", "n_test": "Test students",
                                           "accuracy": "Accuracy", "macro_f1": "Macro F1", "roc_auc_ovr": "ROC-AUC"}),
             hide_index=True)
st.subheader("Next-semester GPA forecast")
st.dataframe(pd.DataFrame(R["gpa"]).round(2).rename(columns={
    "after_semester": "After semester", "mae": "Average error", "mae_same_as_last": "Error if same as last",
    "coverage_80": "Inside 80% range", "mean_width": "Range width"}), hide_index=True)
st.subheader("Second dataset: UCI, 4,424 students")
uci = pd.DataFrame(R["uci"])[["stage", "accuracy", "macro_f1", "roc_auc_ovr", "recall_dropout", "recall_enrolled"]]
uci["stage"] = uci.stage.str.replace("_", " ").str.capitalize()
st.dataframe(uci.round(3).rename(columns={"stage": "Prediction date", "accuracy": "Accuracy", "macro_f1": "Macro F1",
                                          "roc_auc_ovr": "ROC-AUC", "recall_dropout": "Dropouts found",
                                          "recall_enrolled": "Enrolled found"}), hide_index=True)
