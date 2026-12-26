# Dataset

All numbers below come from `python -m experiments.dataset_study` (stored in
`docs/dataset_stats.json`).

## Source

- **Hugging Face:** `imodels/diabetes-readmission` (`train.csv` with 81,410 rows and `test.csv` with
  20,353 rows; the experiments concatenate both and draw their own splits).
- **Origin:** a preprocessed version of the UCI repository dataset "Diabetes 130-US hospitals for
  years 1999-2008": hospital encounters of diabetes patients from 130 US hospitals over ten years.
  The repository file has 101,766 rows; three rows without a recorded gender are absent from the
  Hugging Face version, which has **101,763** rows.
- The three-row difference, the merged age bands and the grouped diagnoses were established by
  comparing both files; the Hugging Face page was not used as a source for the preprocessing.

## Label

`readmitted` is binary. **It marks any readmission, not only a readmission within 30 days.**
Evidence:

- The positive rate is 0.4609 (train 0.4614, test 0.4588). In the original file the outcome has three
  values: `NO` 53.91%, `>30` 34.93%, `<30` 11.16%, and 1 - 0.5391 = 0.4609.
- On the 101,324 rows that could be matched one-to-one to the original file (see below), the binary
  label equals "outcome is not `NO`" in **100%** of the rows.

Consequence for the write-up: the task is "will this patient be readmitted at all", not "within 30
days". The 30-day rule behind the US hospital penalty is a related but narrower definition.
A model that always predicts "not readmitted" reaches **0.5391** accuracy; this is the reference
for every accuracy figure in this project.

## Features

150 input features, all numeric after preprocessing, no missing values:

| Group | Columns |
|---|---|
| Counts (8) | `time_in_hospital`, `num_lab_procedures`, `num_procedures`, `num_medications`, `number_outpatient`, `number_emergency`, `number_inpatient`, `number_diagnoses` |
| Binary (2) | `change` (medication change), `diabetesMed` |
| One-hot, demographics and admission | `race` (5; unknown race is folded into `Other`), `gender` (2), `age` (5 merged bands), `admission_type_id` (4), `discharge_disposition_id` (2), `admission_source_id` (4), `medical_specialty` (16) |
| One-hot, diagnoses | `diag_1`, `diag_2`, `diag_3` with 13 grouped categories each |
| One-hot, drugs and tests | 13 drug columns with 3 or 4 levels (`metformin`, `insulin`, ...), `A1Cresult` (4), `max_glu_serum` (4) |

There are 4 exact duplicate rows, which is negligible.

## Patients and encounters

The Hugging Face file has no patient or encounter id, but several encounters can belong to the same
patient (the original file: 71,515 patients for 101,763 encounters). Matching rows between the two
files on the numeric features, change/diabetesMed, gender, race, insulin, metformin, A1Cresult,
max_glu_serum and age band recovers a patient id for **101,324 rows (99.57%)**; the remaining rows
have a key that is not unique in one of the files. The recovered ids are written to
`data/patient_ids.csv` (not committed).

- 46.2% of the rows belong to a patient with more than one encounter.
- With the random 3,000 / 3,000 split used so far, **3.5%** of the non-members share a patient with a
  member. This is small, but it means that a plain random split is not strictly patient-disjoint.

This makes a patient-disjoint split possible (`src/patients.py`).

## Metrics that suit this dataset

The classes are close to balanced (46/54). Utility is therefore reported as accuracy together with
ROC-AUC and F1 for the readmission task, and always next to the majority-class accuracy of 0.5391.

## Second dataset: Adult (census income)

Used to test whether the conclusions depend on the readmission data.

- **Source:** UCI repository, "Adult" (`adult.data` and `adult.test`, concatenated: 48,842 rows).
  Download with `python scripts/download_data.py --with-adult`.
- **Task:** predict whether a person's yearly income is above 50K (positive rate 0.2393, so a model that
  always answers "not above 50K" reaches 0.7607 accuracy). The classes are imbalanced, which makes F1 and
  ROC-AUC more informative than accuracy here.
- **Features:** 91 after preprocessing. The sampling weight `fnlwgt` and the text column `education`
  (duplicated by `education-num`) are dropped, categorical columns are one-hot encoded and `?` is kept as
  a category.
- **Why this dataset:** it is a standard benchmark in the membership inference literature, small enough for
  the same protocol (members 3,000, non-members 3,000, validation 1,000, test 5,000, pool 36,842), and
  its task is far easier to learn than readmission, which changes how much a model overfits.
- It is not a medical dataset, but it holds sensitive personal attributes.

Undefended results for both datasets are in `figures/tables/baseline_d0.md`.
