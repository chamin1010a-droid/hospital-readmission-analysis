"""데이터 구조 탐색 스크립트"""
import pandas as pd

df = pd.read_csv("data/diabetic_data.csv")

print("=== Target: readmitted ===")
print(df["readmitted"].value_counts())
print()

print("=== Missing values (? or NaN) ===")
for col in df.columns:
    q_count = (df[col] == "?").sum()
    na_count = df[col].isna().sum()
    if q_count > 0 or na_count > 0:
        pct = (q_count + na_count) / len(df) * 100
        print(f"  {col}: ? = {q_count}, NaN = {na_count}  ({pct:.1f}%)")

print()
print("=== Key columns unique values ===")
for col in ["race", "gender", "age", "A1Cresult", "max_glu_serum",
            "insulin", "change", "diabetesMed"]:
    print(f"  {col}: {df[col].unique()}")

print()
print("=== admission_type_id ===")
print(df["admission_type_id"].value_counts().sort_index())

print()
print("=== discharge_disposition_id ===")
print(df["discharge_disposition_id"].value_counts().sort_index())

print()
print("=== Numeric columns stats ===")
numeric_cols = ["time_in_hospital", "num_lab_procedures", "num_procedures",
                "num_medications", "number_outpatient", "number_emergency",
                "number_inpatient", "number_diagnoses"]
print(df[numeric_cols].describe().to_string())

print()
print("=== Same patient multiple encounters ===")
patient_counts = df["patient_nbr"].value_counts()
print(f"  Unique patients: {df['patient_nbr'].nunique()}")
print(f"  Total encounters: {len(df)}")
print(f"  Patients with 2+ encounters: {(patient_counts >= 2).sum()}")
print(f"  Max encounters per patient: {patient_counts.max()}")
