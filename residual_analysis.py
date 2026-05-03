"""
residual_analysis.py
잔차 분석: 중증도로 설명되지 않는 재입원에서 병원 관리 부주의 패턴 찾기

1단계: 환자 요인(중증도)만으로 재입원 예측 모델 학습
2단계: 잔차(실제 - 예측) 계산 → "예상 밖 재입원" 그룹 추출
3단계: 예상 밖 재입원 그룹에서 병원 요인 패턴 분석
"""

import sqlite3
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

from predict_readmission import load_data


# ── 피처 분류 (SHAP 분석 후 논의 결과) ──

# 환자 요인: 병원이 바꿀 수 없는 것
PATIENT_FEATURES = [
    # 과거 이력
    "number_inpatient",        # 과거 입원 횟수
    "number_emergency",        # 과거 응급 방문 횟수
    "number_outpatient",       # 과거 외래 방문 횟수
    "total_prev_visits",       # 과거 방문 총합

    # 입원 중 상태 (환자가 아픈 정도)
    "time_in_hospital",        # 입원 기간
    "num_lab_procedures",      # 검사 횟수
    "num_procedures",          # 시술 횟수
    "num_medications",         # 처방 약물 수
    "number_diagnoses",        # 진단 수

    # 환자 인구통계
    "age_mid",                 # 나이
    "gender_male",             # 남성 여부
    "race_white",              # 백인 여부
    "race_black",              # 흑인 여부

    # 입원 유형
    "admit_emergency",         # 응급 입원
    "admit_urgent",            # 준긴급 입원
    "admit_elective",          # 선택적 입원

    # 진단 그룹 (어떤 병인지는 환자 요인)
    "diag1_circulatory",       # 주진단: 순환기계
    "diag1_respiratory",       # 주진단: 호흡기계
    "diag1_digestive",         # 주진단: 소화기계
    "diag1_diabetes",          # 주진단: 당뇨
    "diag1_injury",            # 주진단: 외상
    "diag1_genitourinary",     # 주진단: 비뇨생식기계
    "diag1_musculoskeletal",   # 주진단: 근골격계
    "has_diabetes_diag",       # 당뇨가 진단에 포함
]

# 병원 요인: 병원이 바꿀 수 있는 것
HOSPITAL_FEATURES = [
    # 퇴원 행선지 (병원이 결정)
    "discharge_home",          # 집으로 퇴원
    "discharge_snf",           # 요양시설로 퇴원
    "discharge_home_health",   # 가정간호로 퇴원
    "discharge_other_hospital",# 다른 병원으로 전원

    # 당뇨 검사/관리
    "a1c_tested",              # A1C 검사 여부
    "glu_tested",              # 혈당 검사 여부
    "diabetesMed_yn",          # 당뇨약 사용 여부
    "change_yn",               # 약물 변경 여부
    "n_drug_changes",          # 약물 변경 건수

    # 개별 약물 변화
    "insulin_enc",             # 인슐린 처방 변화
    "metformin_enc",           # 메트포르민 처방 변화
    "glipizide_enc",           # 글리피지드 처방 변화
    "glyburide_enc",           # 글리부라이드 처방 변화
    "pioglitazone_enc",        # 피오글리타존 처방 변화
    "rosiglitazone_enc",       # 로시글리타존 처방 변화
]

# 한글 매핑
KOREAN_NAMES = {
    "number_inpatient": "과거 입원 횟수",
    "number_emergency": "과거 응급 방문",
    "number_outpatient": "과거 외래 방문",
    "total_prev_visits": "과거 방문 총합",
    "time_in_hospital": "입원 기간",
    "num_lab_procedures": "검사 횟수",
    "num_procedures": "시술 횟수",
    "num_medications": "처방 약물 수",
    "number_diagnoses": "진단 수",
    "age_mid": "나이",
    "gender_male": "남성",
    "race_white": "백인",
    "race_black": "흑인",
    "admit_emergency": "응급 입원",
    "admit_urgent": "준긴급 입원",
    "admit_elective": "선택적 입원",
    "diag1_circulatory": "주진단:순환기",
    "diag1_respiratory": "주진단:호흡기",
    "diag1_digestive": "주진단:소화기",
    "diag1_diabetes": "주진단:당뇨",
    "diag1_injury": "주진단:외상",
    "diag1_genitourinary": "주진단:비뇨생식",
    "diag1_musculoskeletal": "주진단:근골격",
    "has_diabetes_diag": "당뇨 진단 포함",
    "discharge_home": "집으로 퇴원",
    "discharge_snf": "요양시설 퇴원",
    "discharge_home_health": "가정간호 퇴원",
    "discharge_other_hospital": "다른 병원 전원",
    "a1c_tested": "A1C 검사 여부",
    "glu_tested": "혈당 검사 여부",
    "diabetesMed_yn": "당뇨약 사용",
    "change_yn": "약물 변경 여부",
    "n_drug_changes": "약물 변경 건수",
    "insulin_enc": "인슐린 변화",
    "metformin_enc": "메트포르민 변화",
    "glipizide_enc": "글리피지드 변화",
    "glyburide_enc": "글리부라이드 변화",
    "pioglitazone_enc": "피오글리타존 변화",
    "rosiglitazone_enc": "로시글리타존 변화",
}


def step1_severity_model(df):
    """1단계: 환자 요인(중증도)만으로 재입원 예측"""

    print("=" * 60)
    print("  1단계: 중증도 전용 모델 (환자 요인만 사용)")
    print("=" * 60)

    X = df[PATIENT_FEATURES]
    y = df["readmitted_30d"]
    groups = df["patient_nbr"]

    # 동일 분할
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    print(f"환자 요인 피처 수: {len(PATIENT_FEATURES)}개")
    print(f"학습: {len(X_train):,}건 / 테스트: {len(X_test):,}건")

    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()

    params = {
        "objective": "binary",
        "metric": "auc",
        "scale_pos_weight": neg / pos,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "verbose": -1,
        "random_state": 42,
    }

    train_set = lgb.Dataset(X_train, y_train)
    val_set = lgb.Dataset(X_test, y_test, reference=train_set)

    model = lgb.train(
        params, train_set,
        num_boost_round=500,
        valid_sets=[val_set],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)],
    )

    # 테스트셋 예측
    severity_pred = model.predict(X_test)
    auc = roc_auc_score(y_test, severity_pred)

    print(f"\n중증도 전용 모델 AUC: {auc:.4f}")
    print(f"(참고: 전체 모델 AUC: 0.6713)")
    print(f"  → 차이 = {0.6713 - auc:.4f} (병원 요인이 추가로 설명하는 부분)")

    return model, test_idx, severity_pred, y_test


def step2_calculate_residuals(df, test_idx, severity_pred, y_test):
    """2단계: 잔차 계산 및 그룹 분류"""

    print("\n" + "=" * 60)
    print("  2단계: 잔차 계산 - 예상 밖 재입원 찾기")
    print("=" * 60)

    result = pd.DataFrame({
        "actual": y_test.values,
        "severity_pred": severity_pred,
        "residual": y_test.values - severity_pred,
    }, index=test_idx)

    # ── 4개 그룹 분류 ──
    conditions = []
    labels = []

    # 그룹 A: 예상된 재입원 (중증 + 실제 재입원)
    # → 모델이 높게 예측했고, 실제로도 재입원
    high_pred = severity_pred >= np.percentile(severity_pred, 75)
    readmitted = y_test.values == 1
    not_readmitted = y_test.values == 0

    result["group"] = "기타"

    # 예상된 재입원: 예측 상위 25% & 실제 재입원
    mask_expected = readmitted & high_pred
    result.loc[result.index[mask_expected], "group"] = "예상된 재입원"

    # 예상 밖 재입원: 예측 하위 50% & 실제 재입원
    low_pred = severity_pred <= np.percentile(severity_pred, 50)
    mask_surprise = readmitted & low_pred
    result.loc[result.index[mask_surprise], "group"] = "예상 밖 재입원"

    # 정상 퇴원: 예측 하위 50% & 실제 미재입원
    mask_normal = not_readmitted & low_pred
    result.loc[result.index[mask_normal], "group"] = "정상 퇴원"

    # 예상된 미재입원: 예측 상위 25%인데 재입원 안 함
    mask_resilient = not_readmitted & high_pred
    result.loc[result.index[mask_resilient], "group"] = "예상과 달리 미재입원"

    # 통계
    print("\n[그룹별 분포]")
    for grp in ["예상된 재입원", "예상 밖 재입원", "정상 퇴원", "예상과 달리 미재입원", "기타"]:
        mask = result["group"] == grp
        cnt = mask.sum()
        avg_pred = result.loc[mask, "severity_pred"].mean()
        avg_residual = result.loc[mask, "residual"].mean()
        print(f"  {grp:20s}: {cnt:6,}건  평균 예측={avg_pred:.3f}  평균 잔차={avg_residual:+.3f}")

    return result


def step3_compare_hospital_factors(df, test_idx, result):
    """3단계: 예상 밖 재입원 vs 정상 퇴원 - 병원 요인 비교"""

    print("\n" + "=" * 60)
    print("  3단계: 병원 관리 요인 비교")
    print("  (예상 밖 재입원 vs 정상 퇴원)")
    print("=" * 60)

    test_df = df.iloc[test_idx].copy()
    test_df["group"] = result["group"].values

    surprise = test_df[test_df["group"] == "예상 밖 재입원"]
    normal = test_df[test_df["group"] == "정상 퇴원"]
    expected = test_df[test_df["group"] == "예상된 재입원"]

    print(f"\n비교 대상:")
    print(f"  예상 밖 재입원: {len(surprise):,}건 (중증도 낮은데 재입원한 그룹)")
    print(f"  정상 퇴원:      {len(normal):,}건 (중증도 낮고 재입원 안 한 그룹)")
    print(f"  예상된 재입원:  {len(expected):,}건 (중증도 높고 재입원한 그룹)")

    # ── 병원 요인 하나씩 비교 ──
    print(f"\n{'피처':<22s} {'예상 밖 재입원':>14s} {'정상 퇴원':>10s} {'차이':>8s} {'예상된 재입원':>14s}")
    print("-" * 72)

    comparisons = []
    for feat in HOSPITAL_FEATURES:
        kr = KOREAN_NAMES.get(feat, feat)
        val_surprise = surprise[feat].mean()
        val_normal = normal[feat].mean()
        val_expected = expected[feat].mean()
        diff = val_surprise - val_normal

        print(f"{kr:<20s} {val_surprise:>12.3f} {val_normal:>10.3f} {diff:>+8.3f} {val_expected:>12.3f}")

        comparisons.append({
            "피처": kr,
            "예상_밖_재입원": val_surprise,
            "정상_퇴원": val_normal,
            "차이": diff,
            "예상된_재입원": val_expected,
            "abs_diff": abs(diff),
        })

    comp_df = pd.DataFrame(comparisons).sort_values("abs_diff", ascending=False)

    print(f"\n[차이가 큰 순서 - 부주의 후보]")
    print(f"{'순위':>4s} {'피처':<20s} {'예상 밖 재입원':>14s} {'정상 퇴원':>10s} {'차이':>8s}")
    print("-" * 60)
    for i, row in comp_df.head(8).iterrows():
        print(f"  {comp_df.index.get_loc(i)+1:>2d}. {row['피처']:<20s} "
              f"{row['예상_밖_재입원']:>12.3f} {row['정상_퇴원']:>10.3f} {row['차이']:>+8.3f}")

    return comp_df


def step4_cross_analysis(df, test_idx, result):
    """4단계: 핵심 발견 교차 검증"""

    print("\n" + "=" * 60)
    print("  4단계: 핵심 병원 요인 교차 분석")
    print("=" * 60)

    test_df = df.iloc[test_idx].copy()
    test_df["group"] = result["group"].values
    test_df["severity_pred"] = result["severity_pred"].values

    # 중증도 통제: 중증도 예측값이 비슷한(하위 50%) 환자들만 비교
    low_severity = test_df[test_df["severity_pred"] <= test_df["severity_pred"].median()]

    print(f"\n[중증도 하위 50% 환자 내에서의 재입원율 비교]")
    print(f"(중증도를 통제한 상태에서 병원 요인만의 효과)")
    print(f"대상: {len(low_severity):,}건\n")

    # 주요 병원 요인별 교차
    factors = [
        ("집으로 퇴원", "discharge_home"),
        ("다른 병원 전원", "discharge_other_hospital"),
        ("요양시설 퇴원", "discharge_snf"),
        ("가정간호 퇴원", "discharge_home_health"),
        ("A1C 검사 여부", "a1c_tested"),
        ("혈당 검사 여부", "glu_tested"),
        ("당뇨약 사용", "diabetesMed_yn"),
        ("약물 변경 여부", "change_yn"),
    ]

    print(f"{'요인':<18s} {'조건':>6s} {'건수':>6s} {'재입원율':>8s} {'미조건':>6s} {'건수':>6s} {'재입원율':>8s} {'차이':>8s}")
    print("-" * 80)

    for name, col in factors:
        # 해당 요인 = 1인 그룹
        grp1 = low_severity[low_severity[col] == 1]
        grp0 = low_severity[low_severity[col] == 0]

        if len(grp1) == 0 or len(grp0) == 0:
            continue

        rate1 = grp1["readmitted_30d"].mean()
        rate0 = grp0["readmitted_30d"].mean()
        diff = rate1 - rate0

        print(f"{name:<16s} "
              f"{'O':>6s} {len(grp1):>6,} {rate1:>7.1%} "
              f"{'X':>6s} {len(grp0):>6,} {rate0:>7.1%} "
              f"{diff:>+7.1%}")


def step5_actionable_summary(df, test_idx, result):
    """5단계: 예상 밖 재입원 환자의 프로파일"""

    print("\n" + "=" * 60)
    print("  5단계: '예상 밖 재입원' 환자 프로파일")
    print("=" * 60)

    test_df = df.iloc[test_idx].copy()
    test_df["group"] = result["group"].values

    surprise = test_df[test_df["group"] == "예상 밖 재입원"]
    normal = test_df[test_df["group"] == "정상 퇴원"]

    print(f"\n[예상 밖 재입원 환자의 전형적 특성]")
    print(f"(중증도가 낮은데도 재입원한 {len(surprise):,}명)\n")

    # 퇴원 행선지 분포 비교
    print("퇴원 행선지 분포:")
    for col, name in [("discharge_home", "집"),
                       ("discharge_snf", "요양시설"),
                       ("discharge_home_health", "가정간호"),
                       ("discharge_other_hospital", "다른 병원")]:
        s_pct = surprise[col].mean() * 100
        n_pct = normal[col].mean() * 100
        print(f"  {name:<10s}: 예상밖 재입원 {s_pct:5.1f}% vs 정상 퇴원 {n_pct:5.1f}% (차이 {s_pct-n_pct:+.1f}%p)")

    # 당뇨 관리 비교
    print("\n당뇨 관리:")
    for col, name in [("a1c_tested", "A1C 검사 실시"),
                       ("glu_tested", "혈당 검사 실시"),
                       ("diabetesMed_yn", "당뇨약 사용"),
                       ("change_yn", "약물 변경")]:
        s_pct = surprise[col].mean() * 100
        n_pct = normal[col].mean() * 100
        print(f"  {name:<14s}: 예상밖 재입원 {s_pct:5.1f}% vs 정상 퇴원 {n_pct:5.1f}% (차이 {s_pct-n_pct:+.1f}%p)")

    # 복합 조건: 여러 병원 요인이 동시에 부주의인 경우
    print("\n[복합 부주의 패턴]")
    for df_sub, label in [(surprise, "예상밖 재입원"), (normal, "정상 퇴원")]:
        no_a1c = df_sub["a1c_tested"] == 0
        no_glu = df_sub["glu_tested"] == 0
        not_home = df_sub["discharge_home"] == 0
        no_change = df_sub["change_yn"] == 0

        both_no_test = (no_a1c & no_glu).mean() * 100
        all_bad = (no_a1c & no_glu & not_home).mean() * 100

        print(f"  {label}:")
        print(f"    A1C + 혈당 둘 다 미검사: {both_no_test:.1f}%")
        print(f"    위 + 집이 아닌 곳으로 퇴원: {all_bad:.1f}%")


if __name__ == "__main__":
    print("=" * 60)
    print("  잔차 분석: 병원 관리 부주의에 의한 재입원 탐색")
    print("=" * 60)

    # 데이터 로드
    df = load_data()

    # 1단계: 중증도 모델
    model, test_idx, severity_pred, y_test = step1_severity_model(df)

    # 2단계: 잔차 → 그룹 분류
    result = step2_calculate_residuals(df, test_idx, severity_pred, y_test)

    # 3단계: 병원 요인 비교
    comp_df = step3_compare_hospital_factors(df, test_idx, result)

    # 4단계: 교차 분석 (중증도 통제)
    step4_cross_analysis(df, test_idx, result)

    # 5단계: 프로파일
    step5_actionable_summary(df, test_idx, result)

    print("\n[완료]")
