"""
hospital_readmission/setup_db.py
CSV 원본 → SQLite DB 변환 + 데이터 정제

원본: UCI Diabetes 130-US Hospitals (1999-2008)
- diabetic_data.csv: 101,766건, 50개 컬럼
- IDS_mapping.csv: admission_type, discharge_disposition, admission_source 코드표
"""

import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = "hospital.db"
DATA_DIR = Path("data")


def load_and_clean_data():
    """CSV 로드 및 기본 정제"""
    df = pd.read_csv(DATA_DIR / "diabetic_data.csv", na_values="?")

    print(f"원본 데이터: {len(df):,}건, {len(df.columns)}개 컬럼")

    # ── 1. 제거 대상 행 ──
    initial = len(df)

    # 사망/호스피스 퇴원 (재입원 불가능) → discharge_disposition_id: 11,13,14,19,20,21
    dead_ids = [11, 13, 14, 19, 20, 21]
    df = df[~df["discharge_disposition_id"].isin(dead_ids)]
    print(f"  사망/호스피스 퇴원 제거: {initial - len(df):,}건 제거")

    # 성별 불명
    df = df[df["gender"] != "Unknown/Invalid"]
    print(f"  성별 Unknown/Invalid 제거: {initial - len(df):,}건 누적 제거")

    # ── 2. 타겟 변수 정리 ──
    # readmitted: NO, >30, <30 → 이진 분류 (30일 내 재입원 여부)
    df["readmitted_30d"] = (df["readmitted"] == "<30").astype(int)

    # ── 3. 결측치가 너무 많은 컬럼 제거 ──
    # weight(96.9%), payer_code(39.6%) 제거
    # max_glu_serum(94.7%), A1Cresult(83.3%)는 "검사 미실시"라는 의미이므로
    # 결측 자체가 정보 → 별도 플래그로 변환
    df["glu_tested"] = df["max_glu_serum"].notna().astype(int)
    df["glu_result"] = df["max_glu_serum"].fillna("Not Tested")

    df["a1c_tested"] = df["A1Cresult"].notna().astype(int)
    df["a1c_result"] = df["A1Cresult"].fillna("Not Tested")

    drop_cols = ["weight", "payer_code", "max_glu_serum", "A1Cresult"]
    df = df.drop(columns=drop_cols)

    # ── 4. 진단 코드 그룹화 (ICD-9) ──
    for col in ["diag_1", "diag_2", "diag_3"]:
        df[f"{col}_group"] = df[col].apply(map_icd9_group)

    # ── 5. 약물 컬럼 정리 ──
    # 개별 약물 23개 → 변화 없는 약물(No/Steady만 존재)은 거의 정보가 없음
    # 주요 약물만 유지, 나머지는 "당뇨약 변경 개수"로 집약
    minor_drugs = ["acetohexamide", "tolbutamide", "troglitazone", "tolazamide",
                   "examide", "citoglipton", "glipizide-metformin",
                   "glimepiride-pioglitazone", "metformin-rosiglitazone",
                   "metformin-pioglitazone"]
    major_drugs = ["metformin", "repaglinide", "nateglinide", "chlorpropamide",
                   "glimepiride", "glipizide", "glyburide", "pioglitazone",
                   "rosiglitazone", "acarbose", "miglitol", "insulin",
                   "glyburide-metformin"]

    # 약물 변경 개수 (Up 또는 Down인 약물 수)
    all_drugs = minor_drugs + major_drugs
    df["n_drug_changes"] = df[all_drugs].apply(
        lambda row: sum(1 for v in row if v in ("Up", "Down")), axis=1
    )

    # 사소한 약물 컬럼 제거
    df = df.drop(columns=minor_drugs)

    # ── 6. 연령 중앙값 추출 ──
    age_map = {
        "[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35,
        "[40-50)": 45, "[50-60)": 55, "[60-70)": 65, "[70-80)": 75,
        "[80-90)": 85, "[90-100)": 95
    }
    df["age_mid"] = df["age"].map(age_map)

    print(f"\n정제 후 데이터: {len(df):,}건, {len(df.columns)}개 컬럼")
    print(f"30일 내 재입원율: {df['readmitted_30d'].mean():.1%}")
    return df


def map_icd9_group(code):
    """ICD-9 진단 코드 → 질환 그룹 매핑"""
    if pd.isna(code):
        return "Unknown"
    code = str(code)

    # E/V 코드
    if code.startswith("E"):
        return "External"
    if code.startswith("V"):
        return "Supplementary"

    try:
        num = float(code)
    except ValueError:
        return "Unknown"

    if 250 <= num < 251:
        return "Diabetes"
    elif 390 <= num < 460 or num == 785:
        return "Circulatory"
    elif 460 <= num < 520 or num == 786:
        return "Respiratory"
    elif 520 <= num < 580 or num == 787:
        return "Digestive"
    elif 580 <= num < 630 or num == 788:
        return "Genitourinary"
    elif 710 <= num < 740:
        return "Musculoskeletal"
    elif 800 <= num < 1000:
        return "Injury"
    elif 240 <= num < 280:
        return "Endocrine"
    elif 140 <= num < 240:
        return "Neoplasms"
    elif 1 <= num < 140:
        return "Infectious"
    elif 280 <= num < 290:
        return "Blood"
    elif 290 <= num < 320:
        return "Mental"
    elif 320 <= num < 390:
        return "Nervous"
    elif 680 <= num < 710:
        return "Skin"
    elif 740 <= num < 760:
        return "Congenital"
    elif 760 <= num < 780:
        return "Perinatal"
    elif 780 <= num < 800:
        return "Symptoms"
    else:
        return "Other"


def load_id_mappings():
    """IDS_mapping.csv 파싱 (3개 매핑 테이블이 하나의 파일에)"""
    lines = (DATA_DIR / "IDS_mapping.csv").read_text().strip().split("\n")

    tables = {}
    current_table = None
    for line in lines:
        line = line.strip()
        if not line:
            current_table = None
            continue
        if "description" in line and "_id" in line:
            current_table = line.split(",")[0]
            tables[current_table] = []
            continue
        if current_table and "," in line:
            parts = line.split(",", 1)
            try:
                tables[current_table].append({
                    "id": int(parts[0]),
                    "description": parts[1].strip().strip('"')
                })
            except ValueError:
                continue

    return tables


def create_db(df, mappings):
    """SQLite DB 생성"""
    if Path(DB_PATH).exists():
        Path(DB_PATH).unlink()

    conn = sqlite3.connect(DB_PATH)

    # 메인 테이블
    df.to_sql("encounters", conn, index=False)
    print(f"\nencounters 테이블: {len(df):,}행")

    # ID 매핑 테이블들
    for table_name, records in mappings.items():
        map_df = pd.DataFrame(records)
        map_df.to_sql(table_name, conn, index=False)
        print(f"{table_name} 테이블: {len(map_df)}행")

    # 인덱스 생성
    cursor = conn.cursor()
    cursor.execute("CREATE INDEX idx_patient ON encounters(patient_nbr)")
    cursor.execute("CREATE INDEX idx_readmit ON encounters(readmitted_30d)")
    cursor.execute("CREATE INDEX idx_readmit_orig ON encounters(readmitted)")
    cursor.execute("CREATE INDEX idx_diag1 ON encounters(diag_1_group)")
    cursor.execute("CREATE INDEX idx_admission ON encounters(admission_type_id)")
    cursor.execute("CREATE INDEX idx_discharge ON encounters(discharge_disposition_id)")
    conn.commit()

    # DB 크기 확인
    db_size = Path(DB_PATH).stat().st_size / (1024 * 1024)
    print(f"\nDB 파일 크기: {db_size:.1f} MB")

    # 테이블 확인
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    print(f"테이블 목록: {[r[0] for r in cursor.fetchall()]}")

    conn.close()


def verify_db():
    """DB 생성 검증"""
    conn = sqlite3.connect(DB_PATH)

    print("\n=== DB 검증 ===")

    # 기본 통계
    result = pd.read_sql("SELECT COUNT(*) as cnt FROM encounters", conn)
    print(f"총 레코드: {result['cnt'].iloc[0]:,}")

    # 타겟 분포
    result = pd.read_sql("""
        SELECT readmitted, readmitted_30d, COUNT(*) as cnt
        FROM encounters
        GROUP BY readmitted, readmitted_30d
        ORDER BY cnt DESC
    """, conn)
    print(f"\n재입원 분포:\n{result.to_string(index=False)}")

    # 진단 그룹 분포
    result = pd.read_sql("""
        SELECT diag_1_group, COUNT(*) as cnt,
               ROUND(AVG(readmitted_30d) * 100, 1) as readmit_pct
        FROM encounters
        GROUP BY diag_1_group
        ORDER BY cnt DESC
        LIMIT 10
    """, conn)
    print(f"\n주진단별 재입원율 (TOP 10):\n{result.to_string(index=False)}")

    # 매핑 테이블 JOIN 테스트
    result = pd.read_sql("""
        SELECT a.description as admission_type, COUNT(*) as cnt
        FROM encounters e
        JOIN admission_type_id a ON e.admission_type_id = a.id
        GROUP BY a.description
        ORDER BY cnt DESC
    """, conn)
    print(f"\n입원 유형별 분포:\n{result.to_string(index=False)}")

    conn.close()


if __name__ == "__main__":
    print("=" * 60)
    print("Hospital Readmission DB 구축")
    print("=" * 60)

    df = load_and_clean_data()
    mappings = load_id_mappings()
    create_db(df, mappings)
    verify_db()

    print("\n[완료] hospital.db 생성됨")
