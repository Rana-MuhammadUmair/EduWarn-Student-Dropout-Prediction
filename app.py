"""EduWarn dashboard:  streamlit run app.py"""
import streamlit as st

from eduwarn import ui

st.set_page_config(page_title="EduWarn · Student Success", page_icon="🎓", layout="wide")
ui.style()
page = st.navigation({
    "Six-semester study": [
        st.Page("views/dashboard.py", title="Cohort dashboard", icon=":material/dashboard:", default=True),
        st.Page("views/student.py", title="Student 360", icon=":material/person_search:"),
        st.Page("views/evaluation.py", title="Model evaluation", icon=":material/analytics:"),
        st.Page("views/fairness.py", title="Fairness", icon=":material/balance:"),
        st.Page("views/data_methods.py", title="Data and methods", icon=":material/database:"),
    ],
    "Further studies": [
        st.Page("views/early_warning.py", title="Early warning (UCI)", icon=":material/notifications_active:"),
        st.Page("views/oulad_study.py", title="Online courses (OULAD)", icon=":material/laptop_chromebook:"),
        st.Page("views/survival_study.py", title="When students leave", icon=":material/timeline:"),
        st.Page("views/trust_study.py", title="Explanation trust", icon=":material/verified:"),
    ],
})
page.run()
