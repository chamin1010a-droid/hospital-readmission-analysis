"""
predict_readmission.py
LightGBM으로 30일 내 재입원 예측

Olist 프로젝트와 동일 패턴:
- 입원 시점에 알 수 있는 정보 + 입원 중 치료 정보로 퇴원 시 재입원 위험 예측
- 환자 단위 분할 (같은 환자가 train/test에 동시 존재하지 않도록)
"""

import sqlite3
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix,
    precision_recall_curve, average_precision_score
)
import lightgbm as lgb


DB_PATH = "hospital.db"


def load_data():
    """DB에서 데이터 로드 및 피처 생성"""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM encounters", conn)
    conn.close()

    print(f"전체 데이터: {len(df):,}건")
    print(f"재입원율: {df['readmitted_30d'].mean():.1%}")

    # ── 피처 생성 ──

    # 1. 범주형 → 숫자 인코딩
    # 인슐린 변경 방향 (순서형)
    insulin_map = {"No": 0, "Steady": 1, "Up": 2, "Down": 3}
    df["insulin_enc"] = df["insulin"].map(insulin_map)

    # 주요 약물 (순서형: No=0, Steady=1, Down=2, Up=3)
    drug_map = {"No": 0, "Steady": 1, "Down": 2, "Up": 3}
    for drug in ["metformin", "glipizide", "glyburide", "pioglitazone",
                 "rosiglitazone", "insulin"]:
        df[f"{drug}_enc"] = df[drug].map(drug_map)

    # 2. 이진 변환
    df["change_yn"] = (df["change"] == "Ch").astype(int)
    df["diabetesMed_yn"] = (df["diabetesMed"] == "Yes").astype(int)
    df["gender_male"] = (df["gender"] == "Male").astype(int)

    # 3. 진단 그룹 → 주요 그룹 원핫
    top_diags = ["Circulatory", "Respiratory", "Digestive", "Diabetes",
                 "Injury", "Genitourinary", "Musculoskeletal"]
    for diag in top_diags:
        df[f"diag1_{diag.lower()}"] = (df["diag_1_group"] == diag).astype(int)

    # 당뇨가 주진단/부진단/셋째 진단 중 하나인지
    df["has_diabetes_diag"] = (
        (df["diag_1_group"] == "Diabetes") |
        (df["diag_2_group"] == "Diabetes") |
        (df["diag_3_group"] == "Diabetes")
    ).astype(int)

    # 4. 입원 유형 (주요 3개만)
    df["admit_emergency"] = (df["admission_type_id"] == 1).astype(int)
    df["admit_urgent"] = (df["admission_type_id"] == 2).astype(int)
    df["admit_elective"] = (df["admission_type_id"] == 3).astype(int)

    # 5. 퇴원 행선지 그룹화
    df["discharge_home"] = (df["discharge_disposition_id"] == 1).astype(int)
    df["discharge_snf"] = (df["discharge_disposition_id"] == 3).astype(int)
    df["discharge_home_health"] = (df["discharge_disposition_id"] == 6).astype(int)
    df["discharge_other_hospital"] = (
        df["discharge_disposition_id"].isin([2, 5, 22, 23])
    ).astype(int)

    # 6. 과거 이력 총합
    df["total_prev_visits"] = (
        df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
    )

    # 7. 인종 (주요)
    df["race_white"] = (df["race"] == "Caucasian").astype(int)
    df["race_black"] = (df["race"] == "AfricanAmerican").astype(int)

    return df


def select_features(df):
    """피처 선택"""
    feature_cols = [
        # 환자 기본
        "age_mid", "gender_male", "race_white", "race_black",

        # 입원 상황
        "admit_emergency", "admit_urgent", "admit_elective",

        # 입원 중 치료
        "time_in_hospital",
        "num_lab_procedures", "num_procedures", "num_medications",
        "number_diagnoses",

        # 과거 이력 (핵심)
        "number_outpatient", "number_emergency", "number_inpatient",
        "total_prev_visits",

        # 당뇨 관리 지표 (부주의 관련)
        "a1c_tested", "glu_tested",
        "diabetesMed_yn", "change_yn",
        "n_drug_changes",

        # 약물 상세
        "insulin_enc", "metformin_enc", "glipizide_enc",
        "glyburide_enc", "pioglitazone_enc", "rosiglitazone_enc",

        # 진단 그룹
        "diag1_circulatory", "diag1_respiratory", "diag1_digestive",
        "diag1_diabetes", "diag1_injury", "diag1_genitourinary",
        "diag1_musculoskeletal",
        "has_diabetes_diag",

        # 퇴원 행선지
        "discharge_home", "discharge_snf",
        "discharge_home_health", "discharge_other_hospital",
    ]

    return feature_cols


def train_model(df, feature_cols):
    """LightGBM 학습 및 평가"""

    X = df[feature_cols]
    y = df["readmitted_30d"]
    groups = df["patient_nbr"]  # 환자 단위 분할

    # ── 환자 단위 train/test 분할 (80:20) ──
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    print(f"\n학습 데이터: {len(X_train):,}건 (재입원율 {y_train.mean():.1%})")
    print(f"테스트 데이터: {len(X_test):,}건 (재입원율 {y_test.mean():.1%})")

    # 같은 환자가 양쪽에 없는지 확인
    train_patients = set(df.iloc[train_idx]["patient_nbr"])
    test_patients = set(df.iloc[test_idx]["patient_nbr"])
    overlap = train_patients & test_patients
    print(f"환자 중복: {len(overlap)}명 (0이어야 정상)")

    # ── LightGBM ──
    # 불균형 데이터 (재입원 11.4%) → scale_pos_weight 사용
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()

    params = {
        "objective": "binary",
        "metric": "auc",
        "scale_pos_weight": neg_count / pos_count,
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
        params,
        train_set,
        num_boost_round=500,
        valid_sets=[val_set],
        callbacks=[
            lgb.early_stopping(50),
            lgb.log_evaluation(100),
        ],
    )

    # ── 예측 ──
    y_pred_proba = model.predict(X_test)

    # AUC
    auc = roc_auc_score(y_test, y_pred_proba)
    ap = average_precision_score(y_test, y_pred_proba)
    print(f"\n=== 모델 성능 ===")
    print(f"AUC-ROC: {auc:.4f}")
    print(f"Average Precision (PR-AUC): {ap:.4f}")

    # 최적 임계값 찾기 (F1 기준)
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_pred_proba)
    f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-8)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    print(f"최적 임계값 (F1 기준): {best_threshold:.3f}")

    # 이진 예측
    y_pred = (y_pred_proba >= best_threshold).astype(int)
    print(f"\n=== Classification Report (threshold={best_threshold:.3f}) ===")
    print(classification_report(y_test, y_pred,
                                target_names=["재입원 X", "재입원 O"]))

    cm = confusion_matrix(y_test, y_pred)
    print(f"Confusion Matrix:")
    print(f"  TN={cm[0][0]:,}  FP={cm[0][1]:,}")
    print(f"  FN={cm[1][0]:,}  TP={cm[1][1]:,}")

    return model, X_test, y_test, y_pred_proba


def analyze_feature_importance(model, feature_cols):
    """피처 중요도 분석"""
    importance = model.feature_importance(importance_type="gain")
    feat_imp = pd.DataFrame({
        "feature": feature_cols,
        "importance": importance
    }).sort_values("importance", ascending=False)

    # 정규화
    feat_imp["importance_pct"] = (
        feat_imp["importance"] / feat_imp["importance"].sum() * 100
    ).round(1)

    print(f"\n=== Feature Importance (gain) ===")
    print(feat_imp.head(20).to_string(index=False))

    # 카테고리별 중요도 합산
    print(f"\n=== 카테고리별 중요도 ===")

    categories = {
        "과거 이력": ["number_inpatient", "number_emergency", "number_outpatient",
                     "total_prev_visits"],
        "입원 치료": ["time_in_hospital", "num_lab_procedures", "num_procedures",
                     "num_medications", "number_diagnoses"],
        "당뇨 관리(부주의)": ["a1c_tested", "glu_tested", "diabetesMed_yn",
                          "change_yn", "n_drug_changes"],
        "약물 상세": ["insulin_enc", "metformin_enc", "glipizide_enc",
                    "glyburide_enc", "pioglitazone_enc", "rosiglitazone_enc"],
        "퇴원 행선지": ["discharge_home", "discharge_snf",
                      "discharge_home_health", "discharge_other_hospital"],
        "진단 그룹": ["diag1_circulatory", "diag1_respiratory", "diag1_digestive",
                    "diag1_diabetes", "diag1_injury", "diag1_genitourinary",
                    "diag1_musculoskeletal", "has_diabetes_diag"],
        "환자 기본": ["age_mid", "gender_male", "race_white", "race_black"],
        "입원 유형": ["admit_emergency", "admit_urgent", "admit_elective"],
    }

    cat_importance = []
    for cat, feats in categories.items():
        total = feat_imp[feat_imp["feature"].isin(feats)]["importance"].sum()
        cat_importance.append({"category": cat, "importance": total})

    cat_df = pd.DataFrame(cat_importance).sort_values("importance", ascending=False)
    cat_df["importance_pct"] = (
        cat_df["importance"] / cat_df["importance"].sum() * 100
    ).round(1)
    print(cat_df.to_string(index=False))

    return feat_imp


def analyze_risk_groups(df, X_test, y_test, y_pred_proba, test_idx_from_df):
    """위험군별 분석"""
    print(f"\n=== 위험 점수 구간별 실제 재입원율 ===")

    result_df = pd.DataFrame({
        "actual": y_test.values,
        "pred_proba": y_pred_proba,
    })

    # 예측 확률을 5분위로 나누기
    result_df["risk_group"] = pd.qcut(
        result_df["pred_proba"], 5,
        labels=["매우 낮음", "낮음", "보통", "높음", "매우 높음"]
    )

    risk_summary = result_df.groupby("risk_group", observed=True).agg(
        cnt=("actual", "count"),
        actual_readmit=("actual", "mean"),
        avg_pred=("pred_proba", "mean"),
    ).reset_index()
    risk_summary["actual_readmit_pct"] = (risk_summary["actual_readmit"] * 100).round(1)
    risk_summary["avg_pred_pct"] = (risk_summary["avg_pred"] * 100).round(1)

    print(risk_summary[["risk_group", "cnt", "actual_readmit_pct", "avg_pred_pct"]]
          .to_string(index=False))

    # 상위 20% 고위험군 특성
    high_risk = result_df[result_df["risk_group"] == "매우 높음"]
    low_risk = result_df[result_df["risk_group"] == "매우 낮음"]
    print(f"\n상위 20% 고위험군 실제 재입원율: {high_risk['actual'].mean():.1%}")
    print(f"하위 20% 저위험군 실제 재입원율: {low_risk['actual'].mean():.1%}")
    print(f"배율: {high_risk['actual'].mean() / low_risk['actual'].mean():.1f}배")


def compare_with_baseline(y_test):
    """기준선 모델과 비교"""
    print(f"\n=== 기준선 비교 ===")
    base_rate = y_test.mean()
    print(f"전체 평균 재입원율 (기준선): {base_rate:.1%}")
    print(f"기준선 모델 = '모두 재입원 아님' 예측 시:")
    print(f"  Accuracy: {1 - base_rate:.1%}")
    print(f"  AUC: 0.5000 (랜덤)")


if __name__ == "__main__":
    print("=" * 60)
    print("  30일 내 재입원 예측 모델 (LightGBM)")
    print("=" * 60)

    # 1. 데이터 로드
    df = load_data()
    feature_cols = select_features(df)
    print(f"피처 수: {len(feature_cols)}개")

    # 2. 모델 학습
    model, X_test, y_test, y_pred_proba = train_model(df, feature_cols)

    # 3. 기준선 비교
    compare_with_baseline(y_test)

    # 4. 피처 중요도
    feat_imp = analyze_feature_importance(model, feature_cols)

    # 5. 위험군 분석
    # train/test 분할 인덱스 재현
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    _, test_idx = next(gss.split(df[feature_cols], df["readmitted_30d"],
                                  df["patient_nbr"]))
    analyze_risk_groups(df, X_test, y_test, y_pred_proba, test_idx)

    print("\n[완료]")
