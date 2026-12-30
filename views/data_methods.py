import streamlit as st

from eduwarn import ui

suffix = ui.source()
data = ui.records(suffix)
ui.hero("Data and methods", "Where the records come from, what the outcomes mean, and how to use your own.")
if not suffix:
    st.markdown("""
**Data.** The [MIDFIELD public sample](https://github.com/MIDFIELDR/midfielddata) (CC0): real, anonymised records
from three US universities, with semester results and about 3 million individual course grades. The publishers offer
the sample for practice rather than research conclusions. It has no attendance or fee information.

**Outcome, six years after entry**
- **Graduate**: earned a degree.
- **Enrolled**: no degree yet, still attending in year six.
- **Dropout**: no degree and no longer attending, including moves to another university.

**No peeking ahead.** A prediction after semester *k* uses only what was known by then.
""")
st.subheader("Use your own university records")
st.write("Save anonymised records as data/own_records.csv, one row per student per semester, then run "
         "`python -m eduwarn.semesters --data data/own_records.csv`. Retrain before scoring another university.")
st.download_button("Download column template", data.drop(columns="institution_code").head(0).to_csv(index=False),
                   "records_template.csv", icon=":material/download:")
