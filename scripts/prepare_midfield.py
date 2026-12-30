"""Builds data/midfield/*.csv.gz from the public MIDFIELD sample (CC0).

    git clone https://github.com/MIDFIELDR/midfielddata
    pip install pyreadr
    python scripts/prepare_midfield.py path/to/midfielddata

Cohort: first-time (not transfer) students, first seen as first-years in a Fall or Spring term, whose six years
all fall inside their institution's records.
Outcome six years after entry: Graduate = degree earned; Enrolled = no degree but attending in year six or
later; Dropout = no degree and no longer attending (this includes students who moved to another university).
Semesters are Fall and Spring terms only. Rows from the graduation term onward are removed.
"""
import sys
from pathlib import Path
import pandas as pd
import pyreadr

src = Path(sys.argv[1]) / "data"
out = Path(__file__).resolve().parents[1] / "data" / "midfield"
out.mkdir(parents=True, exist_ok=True)
read = lambda name: list(pyreadr.read_r(str(src / f"{name}.rda")).values())[0]
student, term, degree = read("student"), read("term"), read("degree")
term["term"] = term.term.astype(int)
degree["term_degree"] = degree.term_degree.astype(int)

first = term.sort_values("term").groupby("mcid").first()
s = student.set_index("mcid").join(first[["term", "level", "cip6"]], how="inner")
year, digit = s.term // 10, s.term % 10
opened = s.institution.map(term.groupby("institution").term.min())
closed = s.institution.map(term.groupby("institution").term.max() // 10)
keep = ((s.transfer == "First-Time in College") & (s.level == "01 First-year") & (s.term > opened)
        & (year + 6 <= closed) & digit.isin([1, 3]))
s, year, digit = s[keep], year[keep], digit[keep]

limit = (year + 6) * 10 + digit
awarded = degree.groupby("mcid").term_degree.min().reindex(s.index)
graduated = awarded < limit
attending = term.groupby("mcid").term.max().reindex(s.index) >= (year + 5) * 10 + digit
outcome = pd.Series("Dropout", index=s.index)
outcome[attending] = "Enrolled"
outcome[graduated] = "Graduate"

students = pd.DataFrame({
    "student_id": s.index, "intake_year": year, "institution": s.institution.str[-1],
    "program": s.cip6.astype(str).str[:2].astype(int), "sat_math": s.sat_math, "sat_verbal": s.sat_verbal,
    "act_comp": s.act_comp, "over_25": (s.age_desc != "Under 25").astype(int),
    "us_citizen": (s.us_citizen == "Yes").astype(int), "sex": s.sex.astype(str), "race": s.race.astype(str),
    "outcome": outcome,
}).reset_index(drop=True)

t = term[term.mcid.isin(s.index) & (term.term % 10).isin([1, 3])].sort_values(["mcid", "term"]).copy()
t = t[(t.term < t.mcid.map(limit)) & ~(t.term >= t.mcid.map(awarded.where(graduated)))]
slot = (t.term // 10) * 2 + (t.term % 10 == 3)
t["semester"] = t.groupby("mcid").cumcount() + 1
t["term_gap"] = slot - slot.groupby(t.mcid).transform("first") - (t.semester - 1)  # regular terms missed so far
t = t[t.semester <= 6]
semesters = pd.DataFrame({
    "student_id": t.mcid, "semester": t.semester, "term_gap": t.term_gap.astype(int),
    "major": t.cip6.astype(str).str[:2].astype(int), "gpa": t.gpa_term.round(2), "gpa_cumul": t.gpa_cumul.round(2),
    "credits_attempted": t.hours_term_attempt, "credits_earned": t.hours_term,
    "probation": (t.standing.astype(str).isin(["Academic Probation", "Academic Dismissal"])).astype(int),
    "coop": (t.coop.astype(str) == "Yes").astype(int),
})
students = students[students.student_id.isin(semesters.student_id)]
students.to_csv(out / "students.csv.gz", index=False)
semesters.to_csv(out / "semesters.csv.gz", index=False)
print(len(students), "students,", len(semesters), "semester records")
print(students.outcome.value_counts().to_string())

# ---- individual course grades, summarised to one row per student per Fall/Spring term ----
c = read("course")
c = c[c.mcid.isin(students.student_id)].copy()
c["term"] = c.term_course.astype(int)
points = {"A+": 4, "A": 4, "A-": 3.7, "B+": 3.3, "B": 3, "B-": 2.7, "C+": 2.3, "C": 2, "C-": 1.7,
          "D+": 1.3, "D": 1, "D-": 0.7, "F": 0, "U/F": 0}
c["points"] = c.grade.astype(str).map(points)
c["course_id"] = c.abbrev.astype(str) + " " + c.number.astype(str)
area = c.discipline_midfield.astype(str)
c = c.sort_values(["mcid", "term"])
repeated = c.duplicated(["mcid", "course_id"])
flags = pd.DataFrame({
    "mcid": c.mcid, "term": c.term, "courses": 1, "graded": c.points.notna().astype(int),
    "failed": (c.points == 0).astype(int), "d_grades": c.points.between(0.5, 1.4).astype(int),
    "withdrawn": (c.grade.astype(str) == "W").astype(int), "incomplete": (c.grade.astype(str) == "I").astype(int),
    "top_grades": (c.points >= 3.7).astype(int), "repeats": repeated.astype(int),
    "math_points": c.points.where(area == "Mathematics"),
    "science_points": c.points.where(area.str.startswith("Physical Sciences")),
    "english_points": c.points.where(area == "Language and Literature: English"),
    "lowest": c.points,
})
per_term = flags.groupby(["mcid", "term"]).agg(
    {**{k: "sum" for k in ["courses", "graded", "failed", "d_grades", "withdrawn", "incomplete", "top_grades",
                           "repeats"]},
     "math_points": "mean", "science_points": "mean", "english_points": "mean", "lowest": "min"}).reset_index()
summer = c[~(c.term % 10).isin([1, 3])].groupby(["mcid", "term"]).hours_course.sum()

# one row per semester already chosen above; attach course summaries and summer credits taken before it
base = t[["mcid", "semester", "term"]]
rows = base.merge(per_term, on=["mcid", "term"], how="left")
summer_before = summer.reset_index(name="summer_credits")
m = base.merge(summer_before, on="mcid", suffixes=("", "_summer"))
m = m[m.term_summer < m.term].groupby(["mcid", "term"]).summer_credits.sum()
rows["summer_credits"] = m.reindex(pd.MultiIndex.from_frame(rows[["mcid", "term"]])).fillna(0).to_numpy()

# GPA compared with everyone else at the same university in the same term
term["gpa_vs_peers"] = term.gpa_term - term.groupby(["institution", "term"]).gpa_term.transform("mean")
peers = term.drop_duplicates(["mcid", "term"]).set_index(["mcid", "term"]).gpa_vs_peers
rows["gpa_vs_peers"] = peers.reindex(pd.MultiIndex.from_frame(rows[["mcid", "term"]])).round(3).to_numpy()
rows = rows.drop(columns="term").rename(columns={"mcid": "student_id"}).round(3)
rows.to_csv(out / "courses.csv.gz", index=False)
print(len(rows), "course summaries")
