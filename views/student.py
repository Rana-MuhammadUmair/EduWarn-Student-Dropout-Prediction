
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from eduwarn import charts, explain, semesters, ui
from eduwarn.semesters import CLASSES

suffix = ui.source()
R, data, bundle = ui.results(suffix), ui.records(suffix), ui.models(suffix)
ui.hero("Student 360", "One student's history, outlook, reasons and suggested support.")
k = ui.stage_picker(R)
pool = ui.scored(suffix, k).sort_values("p_dropout", ascending=False)
stage = bundle["stages"][k]
ids = pool.student_id.tolist()
sid = st.selectbox("Student (highest risk first; type to search)", ids, min(len(ids) // 8, len(ids) - 1))
row = pool[pool.student_id == sid]
history = data[data.student_id == sid]
seen = history[history.semester <= k]
now = row.iloc[0]
tier = ui.tier(now.p_dropout, stage["threshold"]).item()

ui.cards([("Dropout", f"{now.p_dropout:.0%}", f"risk tier: {tier}", ui.COLORS["Dropout"]),
          ("Graduate", f"{now.p_graduate:.0%}", "within six years", ui.COLORS["Graduate"]),
          ("Still enrolled", f"{now.p_enrolled:.0%}", "at six years", ui.COLORS["Enrolled"])])

left, right = st.columns(2)

with left:
    points = [
        (
            s,
            *m["model"].predict_proba(
                semesters.snapshot(history, s)[m["features"]],
                validate_features=False
            )[0]
        )
        for s, m in bundle["stages"].items() if s <= k
    ]

    fig = go.Figure()
    for i, c in enumerate(CLASSES):
        fig.add_scatter(
            x=[p[0] for p in points],
            y=[p[i + 1] * 100 for p in points],
            name=c,
            mode="lines+markers",
            line=dict(color=ui.COLORS[c], width=3)
        )

    fig.update_xaxes(title="after semester (0 = admission)", dtick=1)
    fig.update_yaxes(title="probability %", range=[0, 105])
    ui.chart(charts.style(fig, 380, "Outlook over time"))

with right:
    graduates = data[
        (data.outcome == "Graduate") &
        ~data.student_id.isin(bundle["test_ids"])
    ]

    q = graduates.groupby("semester").gpa.quantile([0.25, 0.5, 0.75]).unstack()

    fig = go.Figure()
    fig.add_scatter(
        x=q.index, y=q[0.75],
        line=dict(width=0), mode="lines",
        showlegend=False, hoverinfo="skip"
    )
    fig.add_scatter(
        x=q.index, y=q[0.25],
        fill="tonexty",
        fillcolor="rgba(156,156,156,0.18)",
        line=dict(width=0),
        mode="lines",
        name="graduates, middle half"
    )
    fig.add_scatter(
        x=seen.semester, y=seen.gpa,
        name="this student",
        mode="lines+markers",
        line=dict(color=charts.BLUE, width=3)
    )

    if k in bundle["gpa"] and len(seen) and pd.notna(seen.gpa.iloc[-1]):
        low, mid, high = semesters.forecast(bundle["gpa"][k], row)
        fig.add_scatter(
            x=[k + 1], y=[mid],
            name="forecast, 80% range",
            mode="markers",
            marker=dict(color=charts.ORANGE, size=11),
            error_y=dict(
                type="data",
                symmetric=False,
                array=[high - mid],
                arrayminus=[mid - low]
            )
        )

    fig.update_xaxes(title="semester", dtick=1, range=[0.5, 6.5])
    fig.update_yaxes(title="GPA", range=[0, 4.2])
    fig = charts.style(fig, 380, "GPA compared with graduates")
    fig.update_layout(margin=dict(t=100))
    ui.chart(fig)

left, right = st.columns([3, 2])

with left:
    values = explain.shap_values(stage, row).values[0]
    fig = charts.contributions(
        [ui.label(f) for f in stage["features"]],
        values
    )
    fig.update_layout(title_text="Why the dropout estimate is what it is")
    fig.update_xaxes(title="← lowers risk · points · raises risk →")
    ui.chart(fig)

with right:
    st.markdown("**Suggested support**")
    todo = ui.actions(seen) if k else []

    for title, reason in todo:
        st.markdown(f"- **{title}**: {reason}")

    if not todo:
        st.write("Nothing in the record triggers a suggestion.")

    st.caption("Fixed rules applied to the record. An advisor decides what to do.")

if k:
    st.subheader("Semester record")

    columns = {
        "semester": "Semester",
        "gpa": "GPA",
        "gpa_cumul": "Cumulative GPA",
        "credits_earned": "Credits passed",
        "courses": "Courses",
        "failed": "Fails",
        "withdrawn": "Withdrawals",
        "probation": "Probation"
    }

    st.dataframe(
        seen[[c for c in columns if c in seen]].rename(columns=columns),
        hide_index=True
    )

    st.subheader("What-if")

    a, b, c = st.columns(3)

    gpa = a.slider(
        "GPA change", -1.0, 1.0, 0.0, 0.1,
        key=f"g{sid}{k}"
    )
    extra = b.slider(
        "Extra credits passed", 0, 12, 0,
        key=f"c{sid}{k}"
    )

    fails = int(now.get("failed", 0) or 0)

    fewer = (
        c.slider(
            "Failed courses avoided", 0, fails, 0,
            key=f"f{sid}{k}"
        ) if fails else 0
    )

    changed = row.copy()

    for name in ["gpa_last", "gpa_cumulative", "gpa_mean", "gpa_min"]:
        changed[name] = (changed[name] + gpa).clip(0, 4)

    for name in ["gpa_vs_peers", "gpa_vs_peers_last"]:
        if name in changed:
            changed[name] += gpa

    attempted = seen.credits_attempted.sum()

    changed["credits_total"] += extra
    changed["credits_last"] += extra

    changed["credit_pass_rate"] = min(
        1.0,
        (seen.credits_earned.sum() + extra) /
        max(attempted, seen.credits_earned.sum() + extra, 1)
    )

    for name in ["failed", "failed_last"]:
        if name in changed:
            changed[name] = (changed[name] - fewer).clip(0)

    if gpa or extra or fewer:
        new = stage["model"].predict_proba(
            changed[stage["features"]],
            validate_features=False
        )[0, 1]

        st.metric(
            "Dropout estimate with these changes",
            f"{new:.0%}",
            f"{(new - now.p_dropout) * 100:+.0f} points",
            delta_color="inverse"
        )

    st.caption(
        "Shows how the model reacts to different values. "
        "It does not prove the change would alter the outcome."
    )

note = "\n".join([
    f"# Advisor note: {sid}",
    f"Information up to semester {k}.",
    "",
    f"- Dropout: {now.p_dropout:.0%} ({tier})",
    f"- Graduate: {now.p_graduate:.0%}",
    f"- Still enrolled: {now.p_enrolled:.0%}",
    "",
    "## Suggested support",
    *[f"- {t}: {r}" for t, r in (ui.actions(seen) if k else [])],
    "",
    "Model estimate for discussion with the student. It is not a decision."
])

st.download_button(
    "Download advisor note",
    note,
    f"advisor_{sid}.md",
    icon=":material/download:"
)
