"""
readmission_analysis.py
재입원 원인 분리 EDA: 병원 관리 부주의 vs 환자 중증도
"""

import sqlite3
import pandas as pd

DB_PATH = "hospital.db"


def run_query(conn, title, sql):
    """SQL 실행 후 결과 출력"""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    result = pd.read_sql(sql, conn)
    print(result.to_string(index=False))
    return result


def section_negligence(conn):
    """파트 A: 병원 관리 부주의 지표별 재입원율"""

    print("\n" + "#"*60)
    print("#  파트 A: 병원 관리 부주의 지표")
    print("#"*60)

    # A-1. A1C 검사 여부
    run_query(conn, "A-1. A1C 검사 여부별 재입원율", """
        SELECT 
            CASE WHEN a1c_tested = 1 THEN 'A1C 검사함' 
                 ELSE 'A1C 미검사' END as a1c_status,
            COUNT(*) as cnt,
            ROUND(COUNT(*)*100.0 / (SELECT COUNT(*) FROM encounters), 1) as pct,
            ROUND(AVG(readmitted_30d)*100, 2) as readmit_pct
        FROM encounters
        GROUP BY a1c_tested
        ORDER BY a1c_tested DESC
    """)

    # A-2. 혈당(glucose serum) 검사 여부
    run_query(conn, "A-2. Glucose Serum 검사 여부별 재입원율", """
        SELECT 
            CASE WHEN glu_tested = 1 THEN 'Glucose 검사함' 
                 ELSE 'Glucose 미검사' END as glu_status,
            COUNT(*) as cnt,
            ROUND(COUNT(*)*100.0 / (SELECT COUNT(*) FROM encounters), 1) as pct,
            ROUND(AVG(readmitted_30d)*100, 2) as readmit_pct
        FROM encounters
        GROUP BY glu_tested
        ORDER BY glu_tested DESC
    """)

    # A-3. 당뇨약 사용 여부
    run_query(conn, "A-3. 당뇨약 사용 여부별 재입원율", """
        SELECT 
            diabetesMed,
            COUNT(*) as cnt,
            ROUND(COUNT(*)*100.0 / (SELECT COUNT(*) FROM encounters), 1) as pct,
            ROUND(AVG(readmitted_30d)*100, 2) as readmit_pct
        FROM encounters
        GROUP BY diabetesMed
    """)

    # A-4. 약물 변경 여부
    run_query(conn, "A-4. 입원 중 약물 변경 여부별 재입원율", """
        SELECT 
            CASE WHEN change = 'Ch' THEN '약물 변경함'
                 ELSE '약물 변경 안함' END as med_change,
            COUNT(*) as cnt,
            ROUND(COUNT(*)*100.0 / (SELECT COUNT(*) FROM encounters), 1) as pct,
            ROUND(AVG(readmitted_30d)*100, 2) as readmit_pct
        FROM encounters
        GROUP BY change
    """)

    # A-5. 담당 진료과별 재입원율 (주요 과만)
    run_query(conn, "A-5. 담당 진료과별 재입원율 (1000건 이상)", """
        SELECT 
            COALESCE(medical_specialty, 'Unknown/Missing') as specialty,
            COUNT(*) as cnt,
            ROUND(AVG(readmitted_30d)*100, 2) as readmit_pct,
            ROUND(AVG(a1c_tested)*100, 1) as a1c_test_rate
        FROM encounters
        GROUP BY medical_specialty
        HAVING COUNT(*) >= 1000
        ORDER BY readmit_pct DESC
    """)

    # A-6. 복합: A1C + 당뇨약 + 약물변경 조합별 재입원율
    run_query(conn, "A-6. 당뇨 관리 조합별 재입원율", """
        SELECT 
            CASE WHEN a1c_tested = 1 THEN 'A1C O' ELSE 'A1C X' END as a1c,
            diabetesMed as dm_med,
            CASE WHEN change = 'Ch' THEN 'Changed' ELSE 'No Change' END as med_chg,
            COUNT(*) as cnt,
            ROUND(AVG(readmitted_30d)*100, 2) as readmit_pct
        FROM encounters
        GROUP BY a1c_tested, diabetesMed, change
        HAVING COUNT(*) >= 500
        ORDER BY readmit_pct DESC
    """)

    # A-7. A1C 검사 여부를 중증도 통제하고 비교
    run_query(conn, "A-7. 중증도 통제 후 A1C 효과 (과거 입원 0회, 진단 5개 이하 = 경증)", """
        SELECT 
            CASE WHEN a1c_tested = 1 THEN 'A1C 검사함' 
                 ELSE 'A1C 미검사' END as a1c_status,
            COUNT(*) as cnt,
            ROUND(AVG(readmitted_30d)*100, 2) as readmit_pct
        FROM encounters
        WHERE number_inpatient = 0
          AND number_diagnoses <= 5
        GROUP BY a1c_tested
    """)

    run_query(conn, "A-8. 중증도 통제 후 A1C 효과 (과거 입원 1회+, 진단 6개+ = 중증)", """
        SELECT 
            CASE WHEN a1c_tested = 1 THEN 'A1C 검사함' 
                 ELSE 'A1C 미검사' END as a1c_status,
            COUNT(*) as cnt,
            ROUND(AVG(readmitted_30d)*100, 2) as readmit_pct
        FROM encounters
        WHERE number_inpatient >= 1
          AND number_diagnoses >= 6
        GROUP BY a1c_tested
    """)


def section_severity(conn):
    """파트 B: 환자 중증도 지표별 재입원율"""

    print("\n" + "#"*60)
    print("#  파트 B: 환자 중증도 지표")
    print("#"*60)

    # B-1. 과거 1년 입원 횟수
    run_query(conn, "B-1. 과거 1년 입원 횟수별 재입원율", """
        SELECT 
            CASE 
                WHEN number_inpatient = 0 THEN '0회'
                WHEN number_inpatient = 1 THEN '1회'
                WHEN number_inpatient = 2 THEN '2회'
                WHEN number_inpatient <= 4 THEN '3-4회'
                ELSE '5회+'
            END as past_admissions,
            COUNT(*) as cnt,
            ROUND(COUNT(*)*100.0 / (SELECT COUNT(*) FROM encounters), 1) as pct,
            ROUND(AVG(readmitted_30d)*100, 2) as readmit_pct
        FROM encounters
        GROUP BY CASE 
                WHEN number_inpatient = 0 THEN '0회'
                WHEN number_inpatient = 1 THEN '1회'
                WHEN number_inpatient = 2 THEN '2회'
                WHEN number_inpatient <= 4 THEN '3-4회'
                ELSE '5회+'
            END
        ORDER BY MIN(number_inpatient)
    """)

    # B-2. 과거 1년 응급실 방문 횟수
    run_query(conn, "B-2. 과거 1년 응급실 방문 횟수별 재입원율", """
        SELECT 
            CASE 
                WHEN number_emergency = 0 THEN '0회'
                WHEN number_emergency = 1 THEN '1회'
                WHEN number_emergency <= 3 THEN '2-3회'
                ELSE '4회+'
            END as past_er,
            COUNT(*) as cnt,
            ROUND(AVG(readmitted_30d)*100, 2) as readmit_pct
        FROM encounters
        GROUP BY CASE 
                WHEN number_emergency = 0 THEN '0회'
                WHEN number_emergency = 1 THEN '1회'
                WHEN number_emergency <= 3 THEN '2-3회'
                ELSE '4회+'
            END
        ORDER BY MIN(number_emergency)
    """)

    # B-3. 진단 수
    run_query(conn, "B-3. 동시 진단 수별 재입원율", """
        SELECT 
            CASE 
                WHEN number_diagnoses <= 3 THEN '1-3개'
                WHEN number_diagnoses <= 5 THEN '4-5개'
                WHEN number_diagnoses <= 7 THEN '6-7개'
                WHEN number_diagnoses <= 9 THEN '8-9개'
                ELSE '10개+'
            END as n_diag,
            COUNT(*) as cnt,
            ROUND(AVG(readmitted_30d)*100, 2) as readmit_pct
        FROM encounters
        GROUP BY CASE 
                WHEN number_diagnoses <= 3 THEN '1-3개'
                WHEN number_diagnoses <= 5 THEN '4-5개'
                WHEN number_diagnoses <= 7 THEN '6-7개'
                WHEN number_diagnoses <= 9 THEN '8-9개'
                ELSE '10개+'
            END
        ORDER BY MIN(number_diagnoses)
    """)

    # B-4. 입원 기간
    run_query(conn, "B-4. 입원 기간별 재입원율", """
        SELECT 
            CASE 
                WHEN time_in_hospital <= 2 THEN '1-2일'
                WHEN time_in_hospital <= 5 THEN '3-5일'
                WHEN time_in_hospital <= 9 THEN '6-9일'
                ELSE '10-14일'
            END as stay,
            COUNT(*) as cnt,
            ROUND(AVG(readmitted_30d)*100, 2) as readmit_pct
        FROM encounters
        GROUP BY CASE 
                WHEN time_in_hospital <= 2 THEN '1-2일'
                WHEN time_in_hospital <= 5 THEN '3-5일'
                WHEN time_in_hospital <= 9 THEN '6-9일'
                ELSE '10-14일'
            END
        ORDER BY MIN(time_in_hospital)
    """)

    # B-5. 퇴원 행선지 (주요)
    run_query(conn, "B-5. 퇴원 행선지별 재입원율 (500건 이상)", """
        SELECT 
            d.description as discharge_to,
            COUNT(*) as cnt,
            ROUND(AVG(readmitted_30d)*100, 2) as readmit_pct
        FROM encounters e
        JOIN discharge_disposition_id d ON e.discharge_disposition_id = d.id
        GROUP BY d.description
        HAVING COUNT(*) >= 500
        ORDER BY readmit_pct DESC
    """)

    # B-6. 입원 유형 (응급 vs 선택적)
    run_query(conn, "B-6. 입원 유형별 재입원율", """
        SELECT 
            a.description as admission_type,
            COUNT(*) as cnt,
            ROUND(AVG(readmitted_30d)*100, 2) as readmit_pct
        FROM encounters e
        JOIN admission_type_id a ON e.admission_type_id = a.id
        GROUP BY a.description
        HAVING COUNT(*) >= 100
        ORDER BY readmit_pct DESC
    """)

    # B-7. 주진단 그룹
    run_query(conn, "B-7. 주진단 그룹별 재입원율 (상위)", """
        SELECT 
            diag_1_group,
            COUNT(*) as cnt,
            ROUND(AVG(readmitted_30d)*100, 2) as readmit_pct
        FROM encounters
        GROUP BY diag_1_group
        HAVING COUNT(*) >= 500
        ORDER BY readmit_pct DESC
    """)

    # B-8. 인슐린 변경 방향
    run_query(conn, "B-8. 인슐린 사용/변경별 재입원율", """
        SELECT 
            insulin,
            COUNT(*) as cnt,
            ROUND(AVG(readmitted_30d)*100, 2) as readmit_pct
        FROM encounters
        GROUP BY insulin
        ORDER BY readmit_pct DESC
    """)

    # B-9. 약물 수
    run_query(conn, "B-9. 처방 약물 수별 재입원율", """
        SELECT 
            CASE 
                WHEN num_medications <= 5 THEN '1-5개'
                WHEN num_medications <= 10 THEN '6-10개'
                WHEN num_medications <= 15 THEN '11-15개'
                WHEN num_medications <= 20 THEN '16-20개'
                ELSE '21개+'
            END as n_meds,
            COUNT(*) as cnt,
            ROUND(AVG(readmitted_30d)*100, 2) as readmit_pct
        FROM encounters
        GROUP BY CASE 
                WHEN num_medications <= 5 THEN '1-5개'
                WHEN num_medications <= 10 THEN '6-10개'
                WHEN num_medications <= 15 THEN '11-15개'
                WHEN num_medications <= 20 THEN '16-20개'
                ELSE '21개+'
            END
        ORDER BY MIN(num_medications)
    """)


def section_cross(conn):
    """파트 C: 중증도 통제 후 관리 부주의 효과 검증"""

    print("\n" + "#"*60)
    print("#  파트 C: 교차 분석 - 중증도를 통제하고 관리 효과 확인")
    print("#"*60)

    # C-1. 과거 입원 횟수별로 나눈 뒤, 각 그룹 내에서 A1C 효과
    run_query(conn, "C-1. 과거 입원 횟수 x A1C 검사 여부", """
        SELECT 
            CASE 
                WHEN number_inpatient = 0 THEN '과거입원 0회'
                WHEN number_inpatient <= 2 THEN '과거입원 1-2회'
                ELSE '과거입원 3회+'
            END as severity,
            CASE WHEN a1c_tested = 1 THEN 'A1C O' ELSE 'A1C X' END as a1c,
            COUNT(*) as cnt,
            ROUND(AVG(readmitted_30d)*100, 2) as readmit_pct
        FROM encounters
        GROUP BY severity, a1c
        ORDER BY MIN(number_inpatient), a1c_tested DESC
    """)

    # C-2. 퇴원 행선지별로 나눈 뒤, 당뇨약 사용 효과
    run_query(conn, "C-2. 퇴원 행선지(집 vs 시설) x 당뇨약 사용 여부", """
        SELECT 
            CASE 
                WHEN discharge_disposition_id = 1 THEN '집으로 퇴원'
                WHEN discharge_disposition_id IN (3, 4, 5, 22, 23) THEN '시설로 퇴원'
                WHEN discharge_disposition_id = 6 THEN '집+가정간호'
                ELSE '기타'
            END as discharge,
            diabetesMed,
            COUNT(*) as cnt,
            ROUND(AVG(readmitted_30d)*100, 2) as readmit_pct
        FROM encounters
        GROUP BY discharge, diabetesMed
        HAVING COUNT(*) >= 200
        ORDER BY discharge, diabetesMed
    """)

    # C-3. 진단 수별로 나눈 뒤, 약물 변경 효과
    run_query(conn, "C-3. 진단 수(경증 vs 중증) x 약물 변경 여부", """
        SELECT 
            CASE 
                WHEN number_diagnoses <= 5 THEN '진단 1-5개 (경증)'
                WHEN number_diagnoses <= 8 THEN '진단 6-8개 (중등도)'
                ELSE '진단 9개+ (중증)'
            END as severity,
            CASE WHEN change = 'Ch' THEN '약물변경 O' ELSE '약물변경 X' END as med_chg,
            COUNT(*) as cnt,
            ROUND(AVG(readmitted_30d)*100, 2) as readmit_pct
        FROM encounters
        GROUP BY severity, med_chg
        ORDER BY MIN(number_diagnoses), med_chg
    """)


if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH)
    section_negligence(conn)
    section_severity(conn)
    section_cross(conn)
    conn.close()
    print("\n[완료]")
