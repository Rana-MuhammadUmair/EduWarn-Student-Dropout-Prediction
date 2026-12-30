# Data sources and licence

| File | Dataset | Copy used here |
|---|---|---|
| dropout.csv | UCI 697, Predict Students' Dropout and Academic Success (Realinho et al., doi:10.24432/C5MC89) | github.com/hamzaezzine/Predict-students-dropout-and-academic-success-using-machine-learning-algorithms |
| student-mat.csv, student-por.csv | UCI 320, Student Performance (Cortez, doi:10.24432/C5TG7T) | github.com/sachanganesh/student-performance-prediction |

UCI publishes both under CC BY 4.0.

**Difference from the official dropout file:** this copy has 34 features, not 36 ("Admission grade" and
"Previous qualification (grade)" are absent) and re-numbers the category codes. For the final submission,
download the official `data.csv` from https://archive.ics.uci.edu/dataset/697 , save it as
`data/dropout_official.csv`, and run `python -m eduwarn.train` again. It is used automatically.

## OULAD (large-scale study)
`data/oulad/` holds four tables of the Open University Learning Analytics Dataset (Kuzilek, Hlosta, Zdrahal, 2017,
Scientific Data 4:170171, CC BY 4.0), gzip-compressed. Copied from github.com/asb08/predicting-uni-outcomes and
checked identical to the tables in github.com/atharhashmisir/student_dropout. Official page:
https://analyse.kmi.open.ac.uk/open-dataset . The click log (studentVle.csv, 433 MB) is not included.

## midfield/  (real, anonymised student records)
Source: midfielddata, a sample of the MIDFIELD database: https://github.com/MIDFIELDR/midfielddata
Licence: CC0. Three US universities, 1988-2018. Built by `scripts/prepare_midfield.py`, which documents the cohort
rules and outcome definitions. The publishers state the sample is for practice, not for research conclusions.
`courses.csv.gz` summarises about 3 million individual course grades into one row per student per semester.
No attendance or fee information is included.
