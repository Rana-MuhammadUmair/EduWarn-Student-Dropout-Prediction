import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from eduwarn import charts, ui

suffix = ui.source()
R = ui.results(suffix)
ui.hero("Fairness of dropout alerts",
        "Sex and race are never model inputs. This checks whether alerts still treat groups differently.")
k = ui.stage_picker(R)
table = pd.DataFrame(R["stages"][k]["fairness"])
if table.empty:
    st.info("These records have no sex or race columns to audit.")
    st.stop()
for attribute, part in table.groupby("attribute"):
    fig = go.Figure()
    for key, name, color in (("recall", "Dropouts caught", charts.BLUE),
                             ("false_alarm_rate", "False alarms", charts.ORANGE)):
        fig.add_bar(x=part.group, y=part[key] * 100, name=name, marker=dict(color=color, cornerradius=4),
                    text=[f"{v:.0%}" for v in part[key]], textposition="outside")
    fig.update_yaxes(range=[0, 115], title="%")
    ui.chart(charts.style(fig, 360, f"By {attribute}"))
st.dataframe(table.round(3).rename(columns={"attribute": "Attribute", "group": "Group", "students": "Students",
                                            "dropout_rate": "Actual dropout", "recall": "Dropouts caught",
                                            "false_alarm_rate": "False alarms"}), hide_index=True)
st.caption("Groups with fewer than 100 test students are left out. Differences should be reviewed by people "
           "before the alerts are used for any group.")
