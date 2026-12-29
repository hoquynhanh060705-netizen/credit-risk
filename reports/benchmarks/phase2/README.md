# Phase 2 — Benchmark B1–B3 (29/12/2026)

Script: `scripts/benchmark_phase2.py` (chạy lại: `python scripts/benchmark_phase2.py`). Số liệu đầy đủ: `results.json`.
Cohort: TRAIN_FIT + TRAIN_STOP + VALIDATION = 1.297.556 hồ sơ, không đọc TEST. DuckDB 1.5.6, `memory_limit=1500MB`, 2 luồng.

## B1 — DuckDB trên Bronze (Canonical Source Views) so với Silver

| Phép đo | Silver (2 lần) | Bronze (2 lần) |
| --- | --- | --- |
| p2_depth2, 8 lượt `MOD(case_id, 8)`: giây | 124,0 / 123,8 | 122,3 / 116,4 |
| p2_depth2: peak USS GB / spill MB | 1,29–1,30 / 0 | 1,09–1,11 / 0 |
| d01_applprev: giây | 13,4 / 14,6 | 11,9 / 11,5 |
| d01_applprev: peak USS GB / spill MB | 1,76–1,77 / 915–924 | 1,73–1,74 / 677–703 |

Đĩa, 4 bảng được đo: Bronze 908,6 MB, Silver 1.030,7 MB. Toàn bộ release Silver v2: 1.374,2 MB.

Tương đương:
- Dòng nguồn của cohort (4 bảng): số dòng, tổng hash, schema, số NULL theo cột đều trùng.
- p2_depth2 (1.297.556 × 35 cột kể cả chẩn đoán): 0 sai khác.
- **d01_applprev: KHÔNG bit-exact ở float64.** Một số `sum`/`avg` lệch, sai lệch tương đối lớn nhất 4,4e-16.
  Silver chạy hai lần cũng lệch cùng cỡ; Silver ghi shard theo thứ tự dòng khác Bronze nên phép cộng số thực đi theo thứ tự khác
  (chạy 1 luồng vẫn lệch). Ép `float32` (kiểu của ma trận mô hình): 0 sai khác trên cả 3 split (`results.json` → `equivalence.d01_*_float32_bronze_vs_silver`).

## B2 — Comp106: Virtual Feature View so với ma trận pre-joined

| | Ma trận | DuckDB view |
| --- | --- | --- |
| Đọc 3 split, giây (2 lần) | 3,9 / 2,3 | 15,2 / 12,9 |
| Peak USS GB | 1,15–1,19 | 1,87–1,88 |
| Spill MB | 0 | 57–105 |

0 sai khác trên 3 split. View phải `CAST` 91/106 cột (DOUBLE/BIGINT → FLOAT) theo kiểu của ma trận, và đọc từ Gold
`GREL_20261223_foundation_pit1_completion`.

## B3 — Trích xuất trực tiếp so với đọc lại artifact

| Artifact | Dòng | Trích từ Bronze / Silver, giây | Ghi, giây | Đọc lại, giây | MB |
| --- | --- | --- | --- | --- | --- |
| `applprev_t0` | 5.153.192 | 4,4 / 4,1 | 2,9 | 0,16–0,21 | 51,8 |
| `cba_contract_t0` (+ static) | 7.377.269 | 107,1 / 122,0 | 4,3 | 0,44–0,53 | 103,7 |

Artifact từ Bronze và từ Silver: 0 sai khác. Peak USS 1,5–1,9 GB.

## Model Bundle (P0.2)

`WEB_PROTO_B` (V5 pit_remediation/B, 130 biến, 9 categorical) đóng gói rồi nạp lại, chấm 226.794 hồ sơ VALIDATION:
`max |raw − predictions| = 0`, `max |calibrated − predictions| = 0` (`bundle_parity.json`, do nhánh `bundle` của script sinh).

SHA-256 trong manifest chỉ kiểm toàn vẹn tệp, không xác thực nguồn gốc mật mã: ai sửa được tệp thì cũng sửa được manifest.

## Kết luận

Phương án C **khả thi về kỹ thuật cho phạm vi đã đo** (4 bảng: applprev_1, credit_bureau_a_1, a_2, b_2):
- Đọc Bronze không chậm hơn Silver và cho cùng đầu ra (d01: cùng đầu ra ở float32).
- Nên materialize `cba_contract_t0` (đọc lại nhanh hơn trích khoảng 200 lần). `applprev_t0` tùy chọn (tiết kiệm khoảng 4 giây).
- Ma trận pre-joined nhanh hơn view 4–7 lần: nên giữ materialize cho đường training lặp lại.

## Giới hạn

- Một máy, 1–2 lần lặp, OS cache đã ấm (preflight đọc toàn bộ shard Bronze); không đo đọc nguội.
- 13 bảng còn lại chưa đo. View Bronze chỉ tương đương vì 4 bảng này có 0 dòng quarantine; script dừng nếu khác 0.
- Chưa thay thế vai trò kiểm định DQ, split map và lineage của pipeline Silver. Không xóa Silver.
