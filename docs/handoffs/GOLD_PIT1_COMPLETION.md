# Gold PIT1 hoàn thiện — dữ liệu thực nghiệm D126

**Đã phát hành ngày 23/12/2026**, theo DEC-EXP-022. Release `GREL_20261223_foundation_pit1_completion` có **124 đặc trưng**, cùng cohort và thứ tự hồ sơ với ma trận PIT1 đã nghiệm thu. `POST-LOCKBOX EXPLORATORY`, `test_rows: 0`, `pit_certification: NONE`. Lượt này chỉ xây dựng dữ liệu.

- [Manifest Gold](../../data/processed/gold_pit1_completion/GREL_20261223_foundation_pit1_completion/gold_release_manifest.json) và [manifest ma trận](../../data/processed/gold_pit1_completion/matrix/matrix_manifest.json)
- [Quyết định từng cột](../../data/processed/gold_pit1_completion/feature_disposition.csv), [contract kế thừa caution](../../data/processed/gold_pit1_completion/feature_contract.json) và [số liệu theo split](../../data/processed/gold_pit1_completion/report.json)

| Nhóm | Giữ nguyên | Tái tính | Loại |
|---|---:|---:|---:|
| D01 | 22 | 0 | 0 |
| D02 | 7 | 0 | 0 |
| D03 | 13 | 0 | 1 |
| D04 | 0 | 20 | 0 |
| D05 | 0 | 19 | 0 |
| D06 | 9 | 0 | 0 |
| D07 | 16 | 0 | 0 |
| D08 | 0 | 12 | 0 |
| D09 | 0 | 6 | 1 |
| **Tổng từ D126** | **67** | **57** | **2** |

Có **30/57** cột tái tính đổi giá trị ở ít nhất một hồ sơ trên mỗi split, với cùng tập 30 cột. Loại `housing_type` vì toàn NULL trên TRAIN_FIT/STOP. Loại `ratio_annuity_to_monthly_income` vì cùng tử và mẫu với `debt_service_ratio`, với chênh lệch lớn nhất trong ma trận huấn luyện là 0,0000611. Cả 18 cột R-P0-02 chưa xác minh vẫn có trong bản mới. Bốn cột có leakage đã xác nhận và năm cột thuế đã loại ở PIT1 vẫn vắng mặt.

| Split | Hồ sơ | Đổi đếm bureau B | Đổi đếm bureau A | Đổi đếm thẻ | Đổi đếm tiền gửi | Đổi tỷ lệ số dư/niên kim |
|---|---:|---:|---:|---:|---:|---:|
| TRAIN_FIT | 828.906 | 1.513 | 714.921 | 6.185 | 0 | 5.164 |
| TRAIN_STOP | 241.856 | 800 | 227.695 | 1.494 | 0 | 1.273 |
| VALIDATION | 226.794 | 614 | 215.449 | 1.684 | 0 | 1.400 |

Số hồ sơ đổi đếm bureau A phản ánh tổng hợp các thay đổi về ngày thiếu, sự có mặt của slot và tất toán. Dùng phép đếm này để đối chiếu bản dữ liệu, không để ước lượng riêng N14. Ánh xạ ngày/slot của Bureau A vẫn theo quy ước Gold cũ và chưa được xác minh từ nhà cung cấp. Ngày tất toán từ T0 trở đi không làm rơi một slot có mốc bắt đầu quan sát được trước T0 khỏi phép đếm và không chuyển giá trị snapshot của slot closed sang nhóm active. Nhóm closed chỉ tổng hợp giá trị khi có ngày tất toán trước T0.

Ma trận áp dụng các ràng buộc theo ngày ghi trong nguồn. Những ràng buộc này chưa xác nhận lịch sử cập nhật snapshot hay thời điểm thực sự có thông tin. Depth-2 nằm ngoài phiên bản này.

Dùng `credit_risk.gold.pit1_completion.read_matrix_features(matrix_dir, subsplit, columns)` để chọn cột theo danh sách trong manifest. Hàm giữ `case_id` và kiểm checksum của ma trận split. Nhãn ở file `y_*` riêng, được sao byte từ PIT1.

**Kiểm chứng.** Build 581,41 giây; peak 1,333 GB USS và 1,376 GB RSS. 294 tệp lịch sử giữ nguyên SHA-256. Đối chiếu sau phát hành đạt trên payload Gold, ma trận, thứ tự cột và đọc tập con ở cả ba split. Pytest có trọng tâm **53/53 PASS**, exit 0. `fast_verify --scope gold` **4/4 bước PASS**, 77 tests, exit 0. `fast_verify --scope training` **NOT_RUN**. Không fit, mở TEST, ghi MLflow hoặc thay đổi phục vụ. Kiểm chứng trên là kiểm chứng triển khai cục bộ.
