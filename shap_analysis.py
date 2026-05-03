"""
shap_analysis.py
기존 LightGBM 모델에 SHAP 분석을 붙여서
각 피처가 재입원 예측에 얼마나 기여하는지 분해

목적: 피처를 "환자 요인" vs "병원 관리 요인"으로 나누기 전에
      SHAP이 각 피처의 기여도를 어떻게 평가하는지 먼저 확인
"""

import sqlite3
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
import lightgbm as lgb
import shap

# predict_readmission.py에서 동일한 함수 임포트
from predict_readmission import load_data, select_features


def train_and_get_shap():
    """모델 학습 후 SHAP 값 계산"""

    # ── 데이터 로드 (기존과 동일) ──
    df = load_data()
    feature_cols = select_features(df)

    X = df[feature_cols]
    y = df["readmitted_30d"]
    groups = df["patient_nbr"]

    # 동일한 분할
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    # ── 동일 파라미터로 모델 학습 ──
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
            lgb.log_evaluation(0),  # 조용히
        ],
    )

    # ── SHAP 계산 ──
    print("\n[SHAP] TreeExplainer 생성 중...")
    explainer = shap.TreeExplainer(model)

    # 테스트셋 전체에 대해 SHAP 값 계산
    print(f"[SHAP] 테스트셋 {len(X_test):,}건에 대해 SHAP 값 계산 중...")
    shap_values = explainer.shap_values(X_test)

    return model, X_test, y_test, shap_values, feature_cols, explainer


def analyze_shap_global(shap_values, feature_cols):
    """전체 SHAP 요약: 각 피처의 평균 기여도"""

    print("\n" + "=" * 60)
    print("  SHAP 전체 피처 기여도 (mean |SHAP|)")
    print("=" * 60)

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_df = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": mean_abs_shap
    }).sort_values("mean_abs_shap", ascending=False)

    shap_df["pct"] = (shap_df["mean_abs_shap"] / shap_df["mean_abs_shap"].sum() * 100).round(1)

    print(shap_df.to_string(index=False))

    return shap_df


def analyze_shap_by_category(shap_values, feature_cols):
    """
    카테고리별 SHAP 기여도 합산
    
    여기서 핵심: 피처를 아직 "환자 vs 병원"으로 나누지 않고,
    먼저 의미 단위로 묶어서 기여도를 봄
    """

    print("\n" + "=" * 60)
    print("  카테고리별 SHAP 기여도")
    print("=" * 60)

    # 의미 단위 분류 (아직 환자/병원 판단 전)
    categories = {
        "과거 이력": [
            "number_inpatient", "number_emergency", "number_outpatient",
            "total_prev_visits"
        ],
        "퇴원 행선지": [
            "discharge_home", "discharge_snf",
            "discharge_home_health", "discharge_other_hospital"
        ],
        "입원 중 치료 강도": [
            "time_in_hospital", "num_lab_procedures",
            "num_procedures", "num_medications", "number_diagnoses"
        ],
        "당뇨 검사/관리": [
            "a1c_tested", "glu_tested",
            "diabetesMed_yn", "change_yn", "n_drug_changes"
        ],
        "약물 상세": [
            "insulin_enc", "metformin_enc", "glipizide_enc",
            "glyburide_enc", "pioglitazone_enc", "rosiglitazone_enc"
        ],
        "진단 그룹": [
            "diag1_circulatory", "diag1_respiratory", "diag1_digestive",
            "diag1_diabetes", "diag1_injury", "diag1_genitourinary",
            "diag1_musculoskeletal", "has_diabetes_diag"
        ],
        "환자 인구통계": [
            "age_mid", "gender_male", "race_white", "race_black"
        ],
        "입원 유형": [
            "admit_emergency", "admit_urgent", "admit_elective"
        ],
    }

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    feat_to_shap = dict(zip(feature_cols, mean_abs_shap))

    cat_results = []
    for cat, feats in categories.items():
        total = sum(feat_to_shap.get(f, 0) for f in feats)
        cat_results.append({"category": cat, "total_shap": total})

    cat_df = pd.DataFrame(cat_results).sort_values("total_shap", ascending=False)
    cat_df["pct"] = (cat_df["total_shap"] / cat_df["total_shap"].sum() * 100).round(1)

    print(cat_df.to_string(index=False))

    return cat_df


def analyze_shap_direction(shap_values, X_test, feature_cols):
    """
    핵심 피처들의 SHAP 방향 분석:
    값이 높으면 재입원을 올리는지 내리는지
    """

    print("\n" + "=" * 60)
    print("  핵심 피처의 SHAP 방향 분석")
    print("=" * 60)

    # 상위 10개 피처
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_indices = np.argsort(mean_abs_shap)[-10:][::-1]

    for idx in top_indices:
        feat_name = feature_cols[idx]
        feat_values = X_test.iloc[:, idx].values
        feat_shap = shap_values[:, idx]

        # 이진 변수 vs 연속 변수 다르게 처리
        unique_vals = np.unique(feat_values[~np.isnan(feat_values)])

        if len(unique_vals) <= 5:
            # 이진/범주형: 각 값별 평균 SHAP
            print(f"\n  [{feat_name}] (범주형)")
            for val in sorted(unique_vals):
                mask = feat_values == val
                avg_shap = feat_shap[mask].mean()
                count = mask.sum()
                direction = "재입원+" if avg_shap > 0 else "재입원-"
                print(f"    값={val:.0f}: 평균 SHAP={avg_shap:+.4f} ({direction}, n={count:,})")
        else:
            # 연속형: 상/하위 25%로 나눠서
            print(f"\n  [{feat_name}] (연속형)")
            q25 = np.percentile(feat_values, 25)
            q75 = np.percentile(feat_values, 75)

            low_mask = feat_values <= q25
            high_mask = feat_values >= q75

            low_shap = feat_shap[low_mask].mean()
            high_shap = feat_shap[high_mask].mean()

            print(f"    하위 25% (값<={q25:.0f}): 평균 SHAP={low_shap:+.4f}")
            print(f"    상위 25% (값>={q75:.0f}): 평균 SHAP={high_shap:+.4f}")
            print(f"    → 값이 클수록 {'재입원 위험 증가' if high_shap > low_shap else '재입원 위험 감소'}")


def show_example_patients(shap_values, X_test, y_test, feature_cols, explainer):
    """
    실제 환자 사례로 SHAP 분해 보여주기
    - 재입원 예측 정확한 환자
    - 예상 밖 재입원 환자 (잔차 분석 후보)
    """

    print("\n" + "=" * 60)
    print("  개별 환자 SHAP 분해 예시")
    print("=" * 60)

    # 예측 확률 계산
    base_value = explainer.expected_value
    if isinstance(base_value, list):
        base_value = base_value[0]

    pred_proba = 1 / (1 + np.exp(-(base_value + shap_values.sum(axis=1))))

    # 케이스 1: 재입원했고, 모델도 높게 예측 (정확한 예측)
    readmitted = y_test.values == 1
    high_pred = pred_proba > np.percentile(pred_proba, 90)
    correct_high = np.where(readmitted & high_pred)[0]

    if len(correct_high) > 0:
        idx = correct_high[0]
        print(f"\n  [사례 1] 재입원 O, 높은 예측 (정확한 예측)")
        print(f"  예측 확률: {pred_proba[idx]:.1%}")
        _print_shap_breakdown(idx, shap_values, X_test, feature_cols, base_value)

    # 케이스 2: 재입원했는데, 모델은 낮게 예측 (예상 밖 재입원)
    low_pred = pred_proba < np.percentile(pred_proba, 30)
    surprise_readmit = np.where(readmitted & low_pred)[0]

    if len(surprise_readmit) > 0:
        idx = surprise_readmit[0]
        print(f"\n  [사례 2] 재입원 O, 낮은 예측 (예상 밖 재입원 - 부주의 후보)")
        print(f"  예측 확률: {pred_proba[idx]:.1%}")
        _print_shap_breakdown(idx, shap_values, X_test, feature_cols, base_value)

    # 케이스 3: 재입원 안 했고, 모델도 낮게 예측
    not_readmitted = y_test.values == 0
    correct_low = np.where(not_readmitted & low_pred)[0]

    if len(correct_low) > 0:
        idx = correct_low[0]
        print(f"\n  [사례 3] 재입원 X, 낮은 예측 (정상 퇴원)")
        print(f"  예측 확률: {pred_proba[idx]:.1%}")
        _print_shap_breakdown(idx, shap_values, X_test, feature_cols, base_value)


def _print_shap_breakdown(idx, shap_values, X_test, feature_cols, base_value):
    """한 환자의 SHAP 분해를 상위 기여 피처 위주로 출력"""

    patient_shap = shap_values[idx]
    patient_values = X_test.iloc[idx]

    # SHAP 절대값 기준 상위 8개
    top_idx = np.argsort(np.abs(patient_shap))[-8:][::-1]

    print(f"  {'피처':<30s} {'값':>6s} {'SHAP':>10s} {'방향':>8s}")
    print(f"  {'-'*30} {'-'*6} {'-'*10} {'-'*8}")

    for i in top_idx:
        feat = feature_cols[i]
        val = patient_values.iloc[i]
        sv = patient_shap[i]
        direction = "재입원+" if sv > 0 else "재입원-"
        print(f"  {feat:<30s} {val:>6.1f} {sv:>+10.4f} {direction:>8s}")

    print(f"  {'... (나머지 합산)':<30s} {'':>6s} {sum(patient_shap[i] for i in range(len(patient_shap)) if i not in top_idx):>+10.4f}")
    print(f"  {'기저값 (base_value)':<30s} {'':>6s} {base_value:>+10.4f}")


if __name__ == "__main__":
    # 1. 모델 학습 + SHAP 계산
    model, X_test, y_test, shap_values, feature_cols, explainer = train_and_get_shap()

    # 2. 전체 피처 기여도 순위
    shap_df = analyze_shap_global(shap_values, feature_cols)

    # 3. 카테고리별 기여도
    cat_df = analyze_shap_by_category(shap_values, feature_cols)

    # 4. 핵심 피처의 방향 분석
    analyze_shap_direction(shap_values, X_test, feature_cols)

    # 5. 개별 환자 사례
    show_example_patients(shap_values, X_test, y_test, feature_cols, explainer)

    print("\n[완료] SHAP 분석 끝. 이 결과를 보고 피처 분류를 논의하자.")
