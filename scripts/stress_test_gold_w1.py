import sys
from pathlib import Path
import duckdb

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

gold_dir = Path(r"..\credit-risk-data\03_gold\foundation\releases\GREL_20261111_foundation_w1")
silver_dir = Path(r"..\credit-risk-data\02_silver\home_credit_2024\releases\SREL_20261110_train_v2")

con = duckdb.connect()

labels_path = str(gold_dir / "labels" / "gold_labels.parquet").replace("\\", "/")
train_feat_path = str(gold_dir / "feature_tables" / "d01_applprev" / "train_fit.parquet").replace("\\", "/")
silver_applprev_path = str(silver_dir / "batches" / "SBATCH_WAVE_1_20261109T191610Z" / "tables" / "applprev_1" / "*.parquet").replace("\\", "/")

print("=== 1. GOLD LABELS SCHEMA ===")
labels_cols = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{labels_path}')").df()
print(labels_cols[["column_name", "column_type"]])

print("\n=== 2. EXTRACTING 3 REPRESENTATIVE CASES ===")
query = f"""
WITH gold_data AS (
    SELECT 
        l.case_id,
        l.target,
        f.has_d01_applprev_records,
        f.d01_applprev_record_count,
        f.d01_applprev_actualdpd_943P_max,
        f.d01_applprev_credamount_590A_sum,
        f.d01_applprev_annuity_853A_sum
    FROM read_parquet('{labels_path}') l
    JOIN read_parquet('{train_feat_path}') f ON l.case_id = f.case_id
),
clean_case AS (
    SELECT '1_CLEAN_REPAYMENT' as profile_type, *
    FROM gold_data
    WHERE target = 0 
      AND has_d01_applprev_records = true 
      AND d01_applprev_actualdpd_943P_max = 0 
      AND d01_applprev_record_count >= 3
    LIMIT 1
),
delinquent_case AS (
    SELECT '2_SEVERE_DELINQUENT' as profile_type, *
    FROM gold_data
    WHERE target = 1 
      AND has_d01_applprev_records = true 
      AND d01_applprev_actualdpd_943P_max >= 60
    LIMIT 1
),
first_time_case AS (
    SELECT '3_FIRST_TIME_BORROWER' as profile_type, *
    FROM gold_data
    WHERE has_d01_applprev_records = false
    LIMIT 1
)
SELECT * FROM clean_case
UNION ALL
SELECT * FROM delinquent_case
UNION ALL
SELECT * FROM first_time_case
"""

cases_df = con.execute(query).df()
print(cases_df.to_string())

for idx, row in cases_df.iterrows():
    cid = int(row["case_id"])
    ptype = row["profile_type"]
    print(f"\n=================================================================")
    print(f"VERIFYING RAW SILVER RECORDS FOR: {ptype} (case_id={cid})")
    print(f"=================================================================")
    raw_query = f"""
        SELECT 
            case_id,
            num_group1,
            creationdate_885D,
            actualdpd_943P,
            credacc_actualbalance_314A,
            credamount_590A,
            annuity_853A,
            _silver_source_shard,
            _silver_file_row_number
        FROM read_parquet('{silver_applprev_path}')
        WHERE case_id = {cid}
        ORDER BY num_group1
    """
    raw_df = con.execute(raw_query).df()
    if len(raw_df) == 0:
        print(f"-> 0 rows in Silver applprev_1. This confirms true absence of previous loan history.")
    else:
        print(raw_df.to_string())
        
        # Verify math
        print("\n--- Cross-check Aggregation Math ---")
        math_check = con.execute(f"""
            SELECT 
                count(*) as raw_count,
                max(actualdpd_943P) as raw_max_dpd,
                sum(credamount_590A) as raw_sum_credamount,
                sum(annuity_853A) as raw_sum_annuity
            FROM read_parquet('{silver_applprev_path}')
            WHERE case_id = {cid}
        """).df()
        print("Raw Aggregation from Silver:")
        print(math_check.to_string())
        print("Gold Feature Table Values:")
        print(f"count: {row['d01_applprev_record_count']}, max_dpd: {row['d01_applprev_actualdpd_943P_max']}, sum_cred: {row['d01_applprev_credamount_590A_sum']}, sum_annuity: {row['d01_applprev_annuity_853A_sum']}")
