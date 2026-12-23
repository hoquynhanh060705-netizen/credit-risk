import sys
from pathlib import Path
import duckdb

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

silver_dir = Path(r"..\credit-risk-data\02_silver\home_credit_2024\releases\SREL_20261110_train_v2")
batch1_tables = silver_dir / "batches" / "SBATCH_WAVE_1_20261109T191610Z" / "tables"

con = duckdb.connect()

print("=== 1. STATIC_0 INSPECTION ===")
s0_path = str(batch1_tables / "static_0" / "*.parquet").replace("\\", "/")
s0_cols = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{s0_path}')").df()
target_s0 = ["case_id", "credamount_770A", "annuity_780A", "applications30d_658L"]
print(s0_cols[s0_cols["column_name"].isin(target_s0)][["column_name", "column_type"]])

s0_counts = con.execute(f"""
    SELECT count(*) as total_rows, count(distinct case_id) as unique_cases 
    FROM read_parquet('{s0_path}')
""").df()
print("static_0 cardinality:", s0_counts.to_dict(orient="records"))

print("\n=== 2. PERSON_1 INSPECTION ===")
p1_path = str(batch1_tables / "person_1" / "*.parquet").replace("\\", "/")
p1_cols = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{p1_path}')").df()
target_p1 = [
    "case_id", "num_group1", "birth_259D", "gender_992L", "education_927M", 
    "maritalst_703L", "childnum_185L", "housingtype_772L", "incometype_1044T", 
    "mainoccupationinc_384A", "empl_employedtotal_800L"
]
print(p1_cols[p1_cols["column_name"].isin(target_p1)][["column_name", "column_type"]])

p1_counts = con.execute(f"""
    SELECT 
        count(*) as total_rows, 
        count(distinct case_id) as unique_cases,
        count(distinct num_group1) as unique_num_groups,
        min(num_group1) as min_group,
        max(num_group1) as max_group
    FROM read_parquet('{p1_path}')
""").df()
print("person_1 cardinality:", p1_counts.to_dict(orient="records"))

# Check num_group1 = 0 (primary applicant) vs num_group1 > 0 (co-applicants / references)
p1_group0 = con.execute(f"""
    SELECT count(*) as count_group0, count(distinct case_id) as unique_group0
    FROM read_parquet('{p1_path}')
    WHERE num_group1 = 0
""").df()
print("person_1 num_group1=0:", p1_group0.to_dict(orient="records"))

print("\n=== 3. CREDIT_BUREAU_A_1 INSPECTION ===")
cb_path = str(batch1_tables / "credit_bureau_a_1" / "*.parquet").replace("\\", "/")
cb_cols = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{cb_path}')").df()
target_cb = [
    "case_id", "num_group1", "outstandingdebt_522A", "dpdmax_139P", 
    "numberofqueries_373L", "dateofcredstart_181D", "dateofcredend_853D"
]
print(cb_cols[cb_cols["column_name"].isin(target_cb)][["column_name", "column_type"]])

cb_counts = con.execute(f"""
    SELECT 
        count(*) as total_rows, 
        count(distinct case_id) as unique_cases
    FROM read_parquet('{cb_path}')
""").df()
print("credit_bureau_a_1 cardinality:", cb_counts.to_dict(orient="records"))
