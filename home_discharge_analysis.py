"""
home_discharge_analysis.py
집으로 퇴원한 환자 중 재입원 고위험군 탐색

목적: "집으로 퇴원 = 괜찮다고 판단" 한 환자 중에서
      실제로 30일 내 재입원한 환자의 특성을 찾아
      퇴원 의사결정 기준을 제안할 수 있는지 확인
"""

import sqlite3
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

from predict_readmission import load_data


def section1_overview(home_df):
    """1. 집으로 퇴원한 환자 개요"""

    print("=" * 60)
    print("  1. 집으로 퇴원한 환자 개요")
    print("=" * 60)

    total = len(home_df)
    readmit = home_df["readmitted_30d"].sum()
    rate = home_df["readmitted_30d"].mean()

    print(f"전체 데이터: 99,340건")
    print(f"집으로 퇴원: {total:,}건 ({total/99340*100:.1f}%)")
    print(f"그 중 재입원: {readmit:,}건 (재입원율 {rate:.1%})")


def section2_compare_features(home_df):
    """2. 재입원 O vs X 환자 특성 비교 (모든 주요 피처)"""

    print("\n" + "=" * 60)
    print("  2. 집으로 퇴원 환자: 재입원 O vs X 특성 비교")
    print("=" * 60)

    readmit = home_df[home_df["readmitted_30d"] == 1]
    no_readmit = home_df[home_df["readmitted_30d"] == 0]

    features_to_compare = [
        # 과거 이력
        ("number_inpatient", "과거 입원 횟수", "mean"),
        ("number_emergency", "과거 응급 방문", "mean"),
        ("number_outpatient", "과거 외래 방문", "mean"),
        ("total_prev_visits", "과거 방문 총합", "mean"),

        # 환자 상태
        ("time_in_hospital", "입원 기간(일)", "mean"),
        ("num_lab_procedures", "검사 횟수", "mean"),
        ("num_procedures", "시술 횟수", "mean"),
        ("num_medications", "처방 약물 수", "mean"),
        ("number_diagnoses", "진단 수", "mean"),

        # 인구통계
        ("age_mid", "나이", "mean"),
        ("gender_male", "남성 비율", "mean"),

        # 입원 유형
        ("admit_emergency", "응급 입원 비율", "mean"),
        ("admit_urgent", "준긴급 입원 비율", "mean"),
        ("admit_elective", "선택적 입원 비율", "mean"),

        # 진단 그룹
        ("diag1_circulatory", "주진단: 순환기", "mean"),
        ("diag1_respiratory", "주진단: 호흡기", "mean"),
        ("diag1_digestive", "주진단: 소화기", "mean"),
        ("diag1_diabetes", "주진단: 당뇨", "mean"),
        ("has_diabetes_diag", "당뇨 진단 포함", "mean"),

        # 당뇨 관리 (병원 요인)
        ("a1c_tested", "A1C 검사 실시", "mean"),
        ("glu_tested", "혈당 검사 실시", "mean"),
        ("diabetesMed_yn", "당뇨약 사용", "mean"),
        ("change_yn", "약물 변경", "mean"),
        ("n_drug_changes", "약물 변경 건수", "mean"),
        ("insulin_enc", "인슐린 변화", "mean"),
    ]

    print(f"\n재입원 O: {len(readmit):,}건 / 재입원 X: {len(no_readmit):,}건\n")
    print(f"{'피처':<18s} {'재입원 O':>10s} {'재입원 X':>10s} {'차이':>10s} {'배율':>8s}")
    print("-" * 60)

    diffs = []
    for col, name, agg in features_to_compare:
        if col not in home_df.columns:
            continue
        v_yes = readmit[col].mean()
        v_no = no_readmit[col].mean()
        diff = v_yes - v_no
        ratio = v_yes / v_no if v_no != 0 else float('inf')

        print(f"{name:<16s} {v_yes:>10.3f} {v_no:>10.3f} {diff:>+10.3f} {ratio:>7.2f}x")
        diffs.append({"name": name, "col": col, "readmit": v_yes,
                       "no_readmit": v_no, "diff": diff, "ratio": ratio,
                       "abs_diff": abs(diff)})

    diff_df = pd.DataFrame(diffs).sort_values("abs_diff", ascending=False)
    print(f"\n[차이가 큰 순서 Top 8]")
    for i, row in diff_df.head(8).iterrows():
        print(f"  {row['name']:<16s}: 재입원 {row['readmit']:.3f} vs "
              f"미재입원 {row['no_readmit']:.3f} "
              f"(차이 {row['diff']:+.3f}, {row['ratio']:.2f}x)")

    return diff_df


def section3_risk_groups(home_df):
    """3. 주요 위험 인자별 재입원율 세분화"""

    print("\n" + "=" * 60)
    print("  3. 위험 인자별 재입원율 (집으로 퇴원한 환자만)")
    print("=" * 60)

    # 3-1. 과거 입원 횟수별
    print("\n[3-1] 과거 입원 횟수별 재입원율")
    bins = [0, 0, 1, 2, 4, 100]
    labels_list = ["0회", "1회", "2회", "3-4회", "5회+"]
    home_df = home_df.copy()
    home_df["past_admit_grp"] = pd.cut(
        home_df["number_inpatient"],
        bins=[-1, 0, 1, 2, 4, 100],
        labels=labels_list
    )
    grp = home_df.groupby("past_admit_grp", observed=False).agg(
        cnt=("readmitted_30d", "count"),
        readmit_rate=("readmitted_30d", "mean")
    )
    for label, row in grp.iterrows():
        print(f"  {label}: {row['cnt']:>6,.0f}건  재입원율 {row['readmit_rate']:.1%}")

    # 3-2. 나이별
    print("\n[3-2] 나이대별 재입원율")
    home_df["age_grp"] = pd.cut(
        home_df["age_mid"],
        bins=[0, 40, 55, 65, 75, 100],
        labels=["~40", "40-55", "55-65", "65-75", "75+"]
    )
    grp = home_df.groupby("age_grp", observed=False).agg(
        cnt=("readmitted_30d", "count"),
        readmit_rate=("readmitted_30d", "mean")
    )
    for label, row in grp.iterrows():
        print(f"  {label}: {row['cnt']:>6,.0f}건  재입원율 {row['readmit_rate']:.1%}")

    # 3-3. 진단 수별
    print("\n[3-3] 진단 수별 재입원율")
    home_df["diag_grp"] = pd.cut(
        home_df["number_diagnoses"],
        bins=[0, 3, 5, 7, 9, 20],
        labels=["1-3", "4-5", "6-7", "8-9", "9+"]
    )
    grp = home_df.groupby("diag_grp", observed=False).agg(
        cnt=("readmitted_30d", "count"),
        readmit_rate=("readmitted_30d", "mean")
    )
    for label, row in grp.iterrows():
        print(f"  {label}: {row['cnt']:>6,.0f}건  재입원율 {row['readmit_rate']:.1%}")

    # 3-4. A1C 검사 여부
    print("\n[3-4] A1C 검사 여부별 재입원율")
    for val, label in [(1, "검사함"), (0, "미검사")]:
        sub = home_df[home_df["a1c_tested"] == val]
        rate = sub["readmitted_30d"].mean()
        print(f"  {label}: {len(sub):>6,}건  재입원율 {rate:.1%}")

    # 3-5. 입원 유형별
    print("\n[3-5] 입원 유형별 재입원율")
    for col, label in [("admit_emergency", "응급"), ("admit_urgent", "준긴급"),
                        ("admit_elective", "선택적")]:
        sub = home_df[home_df[col] == 1]
        rate = sub["readmitted_30d"].mean()
        print(f"  {label}: {len(sub):>6,}건  재입원율 {rate:.1%}")

    return home_df


def section4_compound_risk(home_df):
    """4. 복합 위험 조건 조합"""

    print("\n" + "=" * 60)
    print("  4. 복합 위험 조건 (집으로 퇴원 환자)")
    print("=" * 60)

    conditions = {
        "과거 입원 1회+": home_df["number_inpatient"] >= 1,
        "과거 입원 2회+": home_df["number_inpatient"] >= 2,
        "과거 입원 3회+": home_df["number_inpatient"] >= 3,
        "진단 7개+": home_df["number_diagnoses"] >= 7,
        "진단 9개+": home_df["number_diagnoses"] >= 9,
        "응급 입원": home_df["admit_emergency"] == 1,
        "나이 65+": home_df["age_mid"] >= 65,
        "나이 75+": home_df["age_mid"] >= 75,
        "A1C 미검사": home_df["a1c_tested"] == 0,
        "당뇨약 사용": home_df["diabetesMed_yn"] == 1,
    }

    # 단일 조건
    print(f"\n[4-1] 단일 조건별 재입원율")
    print(f"{'조건':<18s} {'해당 건수':>8s} {'재입원율':>8s} {'비해당 재입원율':>14s} {'차이':>8s}")
    print("-" * 60)
    for name, mask in conditions.items():
        cnt_yes = mask.sum()
        rate_yes = home_df.loc[mask, "readmitted_30d"].mean()
        rate_no = home_df.loc[~mask, "readmitted_30d"].mean()
        diff = rate_yes - rate_no
        print(f"{name:<16s} {cnt_yes:>8,} {rate_yes:>7.1%} {rate_no:>13.1%} {diff:>+7.1%}")

    # 복합 조건
    print(f"\n[4-2] 복합 조건 재입원율")
    combos = [
        ("과거입원1+ & 진단7+",
         (home_df["number_inpatient"] >= 1) & (home_df["number_diagnoses"] >= 7)),
        ("과거입원1+ & 응급입원",
         (home_df["number_inpatient"] >= 1) & (home_df["admit_emergency"] == 1)),
        ("과거입원2+ & 진단7+",
         (home_df["number_inpatient"] >= 2) & (home_df["number_diagnoses"] >= 7)),
        ("과거입원2+ & 응급 & 진단7+",
         (home_df["number_inpatient"] >= 2) & (home_df["admit_emergency"] == 1)
         & (home_df["number_diagnoses"] >= 7)),
        ("과거입원1+ & 65세+ & 진단7+",
         (home_df["number_inpatient"] >= 1) & (home_df["age_mid"] >= 65)
         & (home_df["number_diagnoses"] >= 7)),
        ("과거입원2+ & 65세+",
         (home_df["number_inpatient"] >= 2) & (home_df["age_mid"] >= 65)),
        ("과거입원3+",
         home_df["number_inpatient"] >= 3),
        ("과거입원2+ & A1C미검사",
         (home_df["number_inpatient"] >= 2) & (home_df["a1c_tested"] == 0)),
        ("과거입원1+ & 당뇨약 & A1C미검사",
         (home_df["number_inpatient"] >= 1) & (home_df["diabetesMed_yn"] == 1)
         & (home_df["a1c_tested"] == 0)),
    ]

    print(f"{'조건':<32s} {'건수':>6s} {'재입원율':>8s} {'전체 재입원중 비중':>18s}")
    print("-" * 70)

    total_readmit = home_df["readmitted_30d"].sum()
    base_rate = home_df["readmitted_30d"].mean()

    for name, mask in combos:
        cnt = mask.sum()
        if cnt == 0:
            continue
        rate = home_df.loc[mask, "readmitted_30d"].mean()
        readmit_in_group = home_df.loc[mask, "readmitted_30d"].sum()
        coverage = readmit_in_group / total_readmit
        print(f"{name:<30s} {cnt:>6,} {rate:>7.1%} {coverage:>17.1%}")

    print(f"\n기준: 전체 집퇴원 재입원율 = {base_rate:.1%} ({total_readmit:,}건)")


def section5_home_model(home_df):
    """5. 집으로 퇴원한 환자만으로 LightGBM 돌려서 예측력 확인"""

    print("\n" + "=" * 60)
    print("  5. 집 퇴원 환자 전용 예측 모델")
    print("=" * 60)

    feature_cols = [
        "number_inpatient", "number_emergency", "number_outpatient",
        "total_prev_visits", "time_in_hospital", "num_lab_procedures",
        "num_procedures", "num_medications", "number_diagnoses",
        "age_mid", "gender_male",
        "admit_emergency", "admit_urgent", "admit_elective",
        "diag1_circulatory", "diag1_respiratory", "diag1_digestive",
        "diag1_diabetes", "has_diabetes_diag",
        "a1c_tested", "glu_tested", "diabetesMed_yn",
        "change_yn", "n_drug_changes", "insulin_enc",
    ]

    existing = [c for c in feature_cols if c in home_df.columns]
    X = home_df[existing]
    y = home_df["readmitted_30d"]
    groups = home_df["patient_nbr"]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()

    print(f"학습: {len(X_train):,}건 / 테스트: {len(X_test):,}건")
    print(f"재입원율: 학습 {y_train.mean():.1%} / 테스트 {y_test.mean():.1%}")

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

    pred = model.predict(X_test)
    auc = roc_auc_score(y_test, pred)
    print(f"\nAUC: {auc:.4f} (전체 모델: 0.6713)")

    # Feature importance
    importance = model.feature_importance(importance_type="gain")
    imp_df = pd.DataFrame({
        "feature": existing,
        "importance": importance,
    }).sort_values("importance", ascending=False)
    imp_df["pct"] = (imp_df["importance"] / imp_df["importance"].sum() * 100).round(1)

    print(f"\n[Feature Importance Top 10]")
    for _, row in imp_df.head(10).iterrows():
        print(f"  {row['feature']:<28s} {row['pct']:>5.1f}%")

    # 위험 점수 구간별 실제 재입원율
    print(f"\n[위험 점수 구간별 재입원율]")
    test_result = pd.DataFrame({
        "actual": y_test.values,
        "pred": pred,
    })
    test_result["risk_group"] = pd.qcut(test_result["pred"], 5,
                                         labels=["매우 낮음", "낮음", "보통", "높음", "매우 높음"])
    grp = test_result.groupby("risk_group", observed=False).agg(
        cnt=("actual", "count"),
        readmit_rate=("actual", "mean"),
        avg_pred=("pred", "mean"),
    )
    for label, row in grp.iterrows():
        print(f"  {label}: {row['cnt']:>5,.0f}건  "
              f"실제 재입원율 {row['readmit_rate']:.1%}  "
              f"예측 평균 {row['avg_pred']:.1%}")

    return model, auc


if __name__ == "__main__":
    print("=" * 60)
    print("  집으로 퇴원한 환자의 재입원 위험 분석")
    print("=" * 60)

    # 데이터 로드
    df = load_data()

    # 집으로 퇴원한 환자만 필터
    home_df = df[df["discharge_home"] == 1].copy()

    # 1. 개요
    section1_overview(home_df)

    # 2. 재입원 O vs X 비교
    diff_df = section2_compare_features(home_df)

    # 3. 위험 인자별 세분화
    home_df = section3_risk_groups(home_df)

    # 4. 복합 위험 조건
    section4_compound_risk(home_df)

    # 5. 전용 모델
    model, auc = section5_home_model(home_df)

    print("\n[완료]")
