# TASK 03A — Mathematical Formulation, Prediction Verification and Error Analysis

- Ngày: 2026-12-08. Vai trò: Mathematical Modeling & Research Analysis Lead (read-only).
- Phạm vi: chỉ đọc. Không fit, không scoring, không đọc LOCKBOX TEST hay artifact dự báo của LOCKBOX. Số liệu LOCKBOX dưới đây trích từ báo cáo đã công bố `reports/lockbox/lockbox_final_report.md`.
- Trạng thái: **READY_FOR_TASK_03_SCOPE_APPROVAL**.

---

## 1. Executive summary

1. **Bài toán:** với mỗi hồ sơ vay i tại thời điểm quyết định T0_i, ước lượng xác suất vỡ nợ có điều kiện trên thông tin khả dụng tại T0, rồi dùng xác suất đó để phân hạng rủi ro. Dự án **không có định nghĩa target và horizon trong tài liệu nguồn**: `data/raw/feature_definitions.csv` không có dòng `target`, và không tìm thấy tài liệu nào xác nhận horizon. Vì vậy target chỉ được mô tả là "nhãn nhị phân do nhà cung cấp dữ liệu gán". Không được gán horizon 12 tháng.
2. **Mô hình phục vụ:** V5 Clean là LightGBM, 134 predictor, 393 cây; đầu ra được hiệu chỉnh bằng Platt fit trên TRAIN_STOP (A = 0,9805; B = 0,0133). Siêu tham số được chọn bằng random search 10 lần thử, tối đa hóa AUC trên **TRAIN_STOP**. Cùng split này cũng dùng cho early stopping và cho fit Platt (`reports/tuning/hyperparameter_tuning_results.json`; `train_v5.py:37,150-153`; `calibration.py:96`). Do đó mọi chỉ số đo trên TRAIN_STOP đều lạc quan.
3. **So sánh dự báo với thực tế đã có khá đầy đủ** trên VALIDATION: AUC, AP, LogLoss, Brier, ECE, decile, tháng, tuần, nhóm khách hàng, DeLong và Holm. Phần còn thiếu:
   - Khoảng tin cậy cho các chỉ số calibration (ECE, gap theo tháng).
   - Phân rã Brier.
   - Sai số tham số của Platt.
   - Score PSI giữa TRAIN và VALIDATION.
   - Confusion matrix tại ngưỡng có cơ sở.

   Tất cả các mục trên đều **DERIVABLE**: tính được từ prediction artifact đã có, không cần fit hay scoring lại.
4. **Sai số tham số của V5 hầu như chưa được đo:**
   - V5 chỉ có một seed.
   - Không có CI cho tham số Platt.
   - Trần 400 cây đang ràng buộc (6/10 lần thử tuning, B, B_R, C và P2 đều chạm trần).

   Bằng chứng gián tiếp hiện có: dao động seed của TabM và CatBoost (3 seed mỗi mô hình), và độ rải AUC giữa 10 lần thử tuning.
5. **Temporal shift được quan sát rõ nhưng nguyên nhân chưa được xác minh:**
   - Tỷ lệ vỡ nợ nền: TRAIN_STOP 3,51% → VALIDATION 4,37% → TEST 2,20%.
   - V5 sau Platt dự báo **thấp hơn** thực tế 10–16% trong các tháng 2020-01..03, nhưng **cao hơn** trên TEST (PD trung bình 3,07% so với tỷ lệ vỡ nợ 2,20%).
   - Giải thích "COVID" hay "label chưa trưởng thành" vẫn là HYPOTHESIS.
6. **R-P0-02 (TASK 02):** bỏ 4 predictor CONFIRMED làm AUC VALIDATION giảm 0,0029 (Holm p ≈ 9,5e-6). Đây chỉ là chênh lệch mô tả, không phải tác động nhân quả của leakage. Mọi số liệu đã công bố của họ V5, P2, E08 và LOCKBOX đều bao gồm 4 predictor này.
7. **Đề xuất:**
   - 03B: chỉ tính toán DERIVABLE.
   - 03C: viết chương toán học và phân tích sai số.
   - 03D (thí nghiệm multi-seed / trần cây cho V5) chỉ mở nếu Human chấp nhận một ngoại lệ DEC mới. Mặc định: ghi nhận là giới hạn nghiên cứu.

---

## 2. Hệ thống ký hiệu thống nhất

| Ký hiệu | Ý nghĩa | Nguồn / ghi chú |
|---|---|---|
| i ∈ {1,…,N} | Hồ sơ vay (`case_id`); mỗi `case_id` là một quan sát | `CLAUDE.md` §3: 1.526.659 `case_id`, không trùng |
| T0_i | Thời điểm quyết định (`date_decision`) | Mọi bộ lọc quá khứ dùng `< T0` (`CLAUDE.md` §4.3) |
| 𝒮 = {S_fit, S_stop, S_val, S_test} | Phân vùng thời gian: 828.906 / 241.856 / 226.794 / 229.103 | `CLAUDE.md` §3; chia theo ngày, không chia ngẫu nhiên |
| 𝒟_k, k = 1..K | Bảng nguồn đa bảng (base, `static_0`, `static_cb_0`, `applprev_1/2`, `credit_bureau_a_1/2`, `credit_bureau_b_1/2`, `person_1/2`, tax, …) | Silver `SREL_20261110_train_v2` |
| r = (i, τ_r, v_r) | Bản ghi của hồ sơ i với mốc thời gian τ_r (nếu có) và giá trị v_r | Nhiều bảng không có τ_r (`static_0`: 152 cột `NO_DATE_ANCHOR`) |
| 𝓘_i | **Tập thông tin lý tưởng** khả dụng tại T0_i: các bản ghi đã *sẵn có* (available) trước T0_i | Không quan sát được: không có availability timestamp |
| Ĩ_i | **Tập thông tin vận hành** = {r : τ_r < T0_i} ∪ {bản ghi không có mốc thời gian} | Ĩ_i ⊄ 𝓘_i đã được chứng minh (R-P0-02: 4 predictor chứa sự kiện sau T0) |
| φ : Ĩ_i → x_i ∈ ℝ^p | Ánh xạ Gold (tổng hợp, tỷ lệ, cờ, mã hóa categorical); p = 134 cho V5 | `gold/feature_wave1..4.py`; ma trận `v5_rev1` |
| Y_i ∈ {0,1} | Nhãn nhị phân `target` do nhà cung cấp gán | **Định nghĩa và horizon H: UNAVAILABLE** |
| π_i = P(Y_i = 1 ∣ 𝓘_i) | PD tiềm ẩn lý tưởng (latent conditional default probability) | Không quan sát được |
| π_φ(x) = P(Y = 1 ∣ φ(Ĩ) = x) | PD tốt nhất đạt được với biểu diễn φ | Không quan sát được |
| F_θ(x) ∈ ℝ | Raw model score (log-odds của LightGBM: init + Σ_m η·h_m(x)) | Booster `model_clean_3way.txt` |
| s(x) = σ(F_θ(x)) | Xác suất chưa hiệu chỉnh (`predict_proba`, cột `y_score`) | `predictions_*_clean_3way.parquet` |
| p̂(x) = clip(σ(A·logit(s(x)) + B)) | **Calibrated PD** (đầu ra phục vụ). Đây là ước lượng, không phải PD thật | `calibration.py:130-160` |
| y_i | Kết cục nhị phân quan sát được | `y_*_v2.parquet` |
| ȳ_S = (1/|S|) Σ_{i∈S} y_i | Tỷ lệ vỡ nợ quan sát trên tập S | |
| p̄_S = (1/|S|) Σ_{i∈S} p̂_i | PD dự báo trung bình trên S | |
| θ | Tham số được học (cấu trúc cây, giá trị lá; trọng số mạng) | |
| λ | Hyperparameter (learning rate, num_leaves, …, trần M = 400 cây) | `training_config_clean_3way.json` |
| ψ = (A, B) | Tham số hiệu chỉnh Platt | `calibrated/calibrator_params.json` |
| ℓ(y, p) = −[y log p + (1−y) log(1−p)] | Binary log-loss | LightGBM `binary_logloss`; `calibration.py:212` |

**Phân biệt bắt buộc:** π_i (lý tưởng, không quan sát được) ≠ π_φ (giới hạn của biểu diễn) ≠ s(x) (xác suất mô hình chưa hiệu chỉnh) ≠ p̂(x) (PD đã hiệu chỉnh) ≠ y_i (kết cục 0/1) ≠ ȳ_S (tần suất quan sát).

---

## 3. Phát biểu bài toán

**Bài toán thực tế:** tại T0_i, ngân hàng cần ước lượng rủi ro vỡ nợ của hồ sơ i để phân hạng LOW/MEDIUM/HIGH/CRITICAL và hỗ trợ Maker–Checker. Các ngưỡng PD 0,03 / 0,08 / 0,15 nằm ở `api/policy_guardrails.py:12-13` và `api/repository.py:515-526`.

**Bài toán thống kê:** ước lượng π_φ(x) từ mẫu {(x_i, y_i)}, i ∈ S_fit ∪ S_stop. Đánh giá trên S_val, là tập ngoài thời gian (OOT) nằm sau tập huấn luyện. Giả định ngầm định: P_train(X, Y) ≈ P_val(X, Y). Giả định này **không đúng** (xem §6, D4).

**Ước lượng V5 (hai tầng):**

1. **Chọn hyperparameter:** λ̂ = argmax_{λ ∈ Λ_10} AUC_{S_stop}(F_{θ̂(λ)}). Λ_10 gồm 10 cấu hình lấy ngẫu nhiên bằng `ParameterSampler` (`tuner.py:46-58`; kết quả ở `reports/tuning/hyperparameter_tuning_results.json`). Siêu tham số V5 lấy nguyên văn từ cấu hình của challenger_v2 (`train_v5.py:37,124-128`).
2. **Học tham số mô hình:** θ̂ = gradient boosting bậc hai, tối thiểu hóa Σ_{i∈S_fit} ℓ(y_i, σ(F_θ(x_i))) + Ω(θ). Trong đó Ω gồm L1 (reg_alpha 5,089) và L2 (reg_lambda 0,811) trên giá trị lá, cùng các ràng buộc num_leaves 45, min_child_samples 200, subsample 0,78 và colsample 0,88. Số cây M̂ được chọn bằng early stopping: dừng khi LogLoss trên S_stop không cải thiện sau 30 vòng, trần 400 (`train_v5.py:150-155`). V5 cho M̂ = 393.
3. **Hiệu chỉnh:** ψ̂ = argmin_{A,B} Σ_{i∈S_stop} ℓ(y_i, σ(A·z_i + B)), với z_i = logit(clip(s_i, 1e-7, 1−1e-7)). Bài toán được giải bằng `LogisticRegression(C=1e9)`, gần như không phạt (`calibration.py:29-35,96`). Ràng buộc A > 0 bảo đảm tính đơn điệu (`calibration.py:100-101`). Đầu ra được kẹp trong [1e-6, 1−1e-6].
4. **Quyết định (ngoài mô hình):** tier = g(p̂), với g là hàm bậc thang tại các ngưỡng chính sách nêu trên. Tài liệu không ghi cơ sở kinh tế của các ngưỡng này.

**Hệ quả của việc dùng chung S_stop:** S_stop được dùng cho chọn λ, chọn M và fit ψ, nên các chỉ số trên S_stop không phải ước lượng không chệch của hiệu năng. S_val là tập đánh giá chính, nhưng cũng đã được xem nhiều lần qua E01–E10 và TASK 02, nên mọi kết luận trên VALIDATION ở các thí nghiệm sau đều mang tính exploratory.

---

## 4. Đối chiếu lý thuyết với implementation

| Phương pháp | Vai trò | Đầu vào | Biểu diễn / hàm mục tiêu như đã triển khai | Tham số / hyperparameter | Đầu ra | Khác biệt so với lý thuyết hoặc bài báo gốc | Bằng chứng |
|---|---|---|---|---|---|---|---|
| **LightGBM (V5 Clean)** | Mô hình phục vụ API | x ∈ ℝ^134 (9 categorical theo vocabulary cố định) | F(x) = F_0 + Σ_{m≤M̂} η h_m(x), h_m là cây lá-tối-đa; mục tiêu binary log-loss + L1/L2 trên lá | λ như §3; seed 42, `deterministic=True` | s(x) | Sau `best_iteration` không có cây nào bị cắt bỏ thêm; `early_stopping_triggered: true` ghi trong config là cờ sai (Erratum TASK-P0) | `train_v5.py:148-155`; `training_config_clean_3way.json`; `CHANGELOG.md:302-310` |
| **Platt scaling** | Hiệu chỉnh V5 và các nhánh ensemble | s(x) | p̂ = σ(A·logit s + B); MLE trên S_stop | ψ = (A, B) = (0,98051; 0,01330) | p̂ | Bài báo gốc (Platt 1999) dùng điểm SVM và nhãn làm mượt (target smoothing); ở đây đầu vào là logit của xác suất và nhãn 0/1 thô, đúng hơn với tên gọi "logistic recalibration". A ≈ 1 nên mapping gần như chỉ dịch intercept | `calibration.py:71-160`; `e02_calibration_audit.md` |
| **CatBoost (E01)** | Challenger, đầu vào cho E03 | 134 biến | Ordered boosting dạng `boosting_type=Plain`; Logloss; trọng số theo thời gian w ∝ exp(−ln2·age/h) với h ∈ {∞, 6, 3} tháng, chuẩn hóa mean(w) = 1 | depth 6, lr 0,05, 2.500 vòng, od 100 trên S_stop, Bayesian bootstrap | s(x) | `Plain` không phải biến thể Ordered mặc định của bài báo CatBoost; số vòng tốt nhất (2.260–2.498) gần trần 2.500 | `catboost_e01.py:24-31,58-73`; `e01_catboost_audit.md:16-37` |
| **TabM-mini + PLE (E04)** | Thành phần DL trong mọi ensemble | 134 biến; PLE 16 bin theo phân vị của TRAIN_FIT | MLP dùng chung với k = 16 "góc nhìn" qua adapter Rademacher; loss = trung bình BCE của từng head; dự báo = trung bình σ của k head | d_hidden 256, 3 block, dropout 0,15, AdamW lr 2e-3, cosine, patience 5, tối đa 25 epoch | s(x) | Khớp TabM (Gorishniy và cộng sự, ICLR 2025) ở loss và cách lấy trung bình. Khác: kích hoạt PLE là SiLU; chỉ có biến thể "mini" (một adapter nhân) | `tabm.py:96-193`; `run_e04_tabm.py:77-182`; `e04_tabm_audit.md:11-29` |
| **PLE** | Mã hóa số cho TabM | x_j | e_j = SiLU(W_j·clamp((x_j − b_{j,t})/w_{j,t}, 0, 1)_t + c_j) | 16 bin phân vị, d_emb 4 | ℝ^{p·4} | Đúng định nghĩa mã hóa tuyến tính từng đoạn; cạnh bin chỉ fit trên TRAIN_FIT | `tabm.py:48,96-115` |
| **GRU (E06)** | Sinh đặc trưng chuỗi cho LightGBM | Chuỗi `applprev_1` có `creationdate < T0` (16 chiều mỗi sự kiện) | Linear+LN+SiLU → GRU(64) → head log-odds ở bước cuối; BCE; OOF 5-fold trong TRAIN_FIT | 8 epoch, lr 2e-3, wd 1e-4, inner-val 20% | Logit OOF → biến cho `lgbm_e06` | Các fold OOF là `StratifiedKFold(shuffle=True)` **ngẫu nhiên trong TRAIN_FIT**. Chúng chỉ dùng để sinh đặc trưng, không dùng để đánh giá, nhưng không phải fold theo thời gian | `sequence_e06_e07.py:219-236,253-295` |
| **CoLES (E07)** | Embedding tự giám sát | Như E06 | InfoNCE đối xứng: ½[CE(z1 z2ᵀ/τ) + CE(z2 z1ᵀ/τ)]; hai view là chuỗi con | τ = 0,10, keep_prob 0,6 | Embedding 8 chiều → LightGBM | Khớp CoLES (Babaev 2022) về loss contrastive; cách sinh view là biến thể "split-subsequence" của dự án | `sequence_e06_e07.py:477-480` |
| **"GATv2" (E08)** | Đặc trưng đồ thị ego (case ← prev, cba) cho LightGBM | Node: case, `applprev`, hợp đồng `cba` (lọc `< T0` theo slot, tối đa 20 hợp đồng) | e_{ij} = aᵀ tanh(W_q h_i + W_k h_j); α = masked softmax; thông điệp = Σ α W_v h_j; 5-fold OOF có giám sát, cộng nhánh SSL che 25% thuộc tính | h, lr 2e-3, 8 epoch, aux 0,25 | Logit, embedding 4 chiều, α → `lgbm_p2_e08_*` | **Khác GATv2** (Brody 2022): dùng tanh thay LeakyReLU, chỉ một head, đồ thị hình sao 1 tầng (ego-graph) chứ không phải đồ thị tổng quát. Đúng hơn nên gọi là "additive attention kiểu GATv2" | `hetero_gnn_e08.py:451-489,524-536` |
| **Stacking/ensemble** | P2 `ens_p2_tabm`; E08 `ens_p2_gnn_tabm`; E10 | logit của từng nhánh | `logit_stack`: hồi quy logistic gần như không phạt trên [logit p_gbdt, logit p_dl(, logit p_gnn)], ràng buộc β > 0; fit trên S_stop | E08: β_gbdt 0,855, β_tabm 0,125, β_gnn 0,0092 | p̂_ens | Bộ stacker fit trên chính S_stop đã dùng để early-stop các nhánh, nên có độ lạc quan nhẹ trên S_stop | `ensemble.py:1-8,84-103`; `e08_hetero_gnn_audit.md:48`; `p2_e09_bureau_depth2_audit.md:53` |
| **P2 / E09** | LightGBM 166 biến (134 + depth-2 bureau + chuỗi) | `credit_bureau_a_2/b_2` lọc PIT theo số học tháng | Như V5 với siêu tham số của V5 | 400 cây (chạm trần) | s(x) | — | `bureau_depth2_p2_e09.py:1-12`; `p2_e09_bureau_depth2_audit.md:47` |

**Kết luận đối chiếu:** chỉ V5 và Platt cần trình bày chi tiết trong chương toán học. Các challenger có thể gộp vào một bảng như trên. Hai điểm phải ghi rõ trong luận văn:
- E08 không phải GATv2 nguyên bản.
- Platt ở đây là logistic recalibration trên logit của xác suất.

---

## 5. Evidence inventory (so sánh dự báo với thực tế)

Ghi chú về "prediction type": **raw** = s(x); **cal** = p̂ sau Platt hoặc stacker. AUC, AP và Gini không đổi qua Platt vì Platt là phép biến đổi đơn điệu với A > 0.

| Evidence | Split | Model / version | Prediction type | Source artifact | Status | Limitation |
|---|---|---|---|---|---|---|
| ROC-AUC, Gini, KS, LogLoss, Brier, PR-AUC | VAL | V5 Clean | raw | `models/challenger_v5/metrics_clean_3way.json` (AUC 0,775809; KS 0,412147; LogLoss 0,158245) | VERIFIED | Không có CI |
| LogLoss, Brier, ECE trước và sau Platt / shift / isotonic | VAL | V5 Clean | raw và cal | `reports/experiments/e02_calibration_audit.md:21-28` (ECE 0,008047 → 0,005903) | VERIFIED | ECE dùng 10 bin phân vị; không có CI |
| Mean PD so với tỷ lệ vỡ nợ theo tháng | VAL | V5 Clean | raw và cal | `e02_calibration_audit.md:34-41`; `challenger_v5_3way_audit.md` §3d | VERIFIED | 2020-04 chỉ có 4.113 dòng; không có CI |
| Calibration theo decile, theo tháng, Gini theo tuần, 5 nhóm khách hàng | TRAIN_STOP, VAL | A, B, B_R, C (TASK 02) | cal (chỉ số), raw (DeLong, Gini) | `reports/experiments/v5_pit_remediation_audit.{md,json}` | VERIFIED (Codex LGTM) | POST-LOCKBOX EXPLORATORY; một seed |
| DeLong ghép cặp + Holm | VAL | A/B/B_R/C; E01–E10; P2 | raw | Audit TASK 02 §9; `e08_hetero_gnn_audit.md:54-59`; `challenger_v5_3way_audit.md` §3c | VERIFIED | Chỉ cho AUC; VAL đã được xem nhiều lần |
| Composite weekly stability + bootstrap CI | VAL (13 tuần trưởng thành) | V5, P2, E08 | raw | `e08_hetero_gnn_audit.md:76-94` (V5 0,4230) | VERIFIED | **Hai định nghĩa tuần khác nhau**: 13 tuần (tháng ≥ 10.000 dòng) cho V5 = 0,4230, còn TASK 02 dùng 15 tuần cho A = 0,1037. Không được trộn |
| AUC theo tháng; score PSI theo tháng (gốc 2020-01) | VAL | V5, V4, Champion A | raw | `challenger_v5_3way_audit.json` (`monthly_auc`, `temporal_psi`: 0,0028 / 0,0028 / 0,0381) | VERIFIED | Chỉ đo PSI bên trong VAL |
| Feature CSI cho 134 biến | TRAIN_FIT → VAL | V5 | — | `models/challenger_v5/stability_report_train_vs_val.json` (mean 0,1848; max 4,446; 118/6/10) | VERIFIED | Chỉ có thống kê biên, không có đa biến |
| Độ phủ / drift theo tháng 2019 | TRAIN_FIT + TRAIN_STOP | 134 biến | — | `reports/audits/p0_feature_temporal_coverage.md` (R-P0-01) | VERIFIED | Ngưỡng do Coder chọn |
| Hiệu năng theo nhóm lịch sử (NO_HISTORY, …) | VAL | P2, E08 | raw | `p2_e09_bureau_depth2_audit.md:126-150` (NO_HISTORY_TOTAL AUC 0,7132 so với HAS_HISTORY 0,8173) | VERIFIED | Không có CI |
| Độ dao động theo seed | TRAIN_STOP, VAL | TabM (3 seed), CatBoost (3 seed) | raw | `e04_tabm_audit.md:11-29` (VAL 0,778516 ± 0,001602); `e01_catboost_audit.md:33-35` | VERIFIED | **Không có cho LightGBM V5** |
| Độ nhạy theo hyperparameter | TRAIN_STOP | 10 cấu hình LightGBM | raw | `reports/tuning/hyperparameter_tuning_results.json` (AUC 0,76944–0,77238; 6/10 chạm 400 cây) | VERIFIED | Ma trận lúc tuning là cấu hình challenger_v2; không có VAL |
| AUC, PR-AUC, LogLoss, Brier, ECE, PD trung bình, nhóm khách hàng, SLA | TEST (LOCKBOX) | V5 Platt, SR11-7, P2, E08, E10 | cal | `reports/lockbox/lockbox_final_report.md:7-56` (V5: AUC 0,805574; PD trung bình 0,0307 so với tỷ lệ vỡ nợ 0,0220; ECE 0,00877) | VERIFIED (chỉ dùng báo cáo đã công bố) | Một lần duy nhất; bao gồm 4 predictor R-P0-02; không được mở lại artifact |
| Confusion matrix tại ngưỡng | — | — | — | Không có artifact. `y_pred = (y_prob ≥ 0,05)` ở `train_v5.py:194` là ngưỡng tùy ý | UNAVAILABLE / DERIVABLE | Ngưỡng tier 0,03/0,08/0,15 có trong code nhưng không có tài liệu cơ sở |
| CI cho ECE, gap theo tháng, AP, LogLoss | VAL | V5 | cal | — | DERIVABLE | Cần bootstrap trên prediction đã có |
| Phân rã Brier (Murphy) | VAL, TRAIN_STOP | V5, A/B/B_R/C | cal | — | DERIVABLE | Phụ thuộc cách chia bin |
| Calibration slope / intercept (Cox) | VAL | V5 | cal | — | DERIVABLE | Chỉ dùng chẩn đoán; không dùng để hiệu chỉnh lại |
| Sai số chuẩn của Platt (A, B) và khoảng tin cậy PD | TRAIN_STOP | V5 | raw → cal | — | DERIVABLE (Fisher information hoặc bootstrap trên s_i của TRAIN_STOP) | Không phản ánh sai số của θ |
| Score PSI TRAIN_STOP → VAL | TRAIN_STOP, VAL | V5 | raw | `predictions_train_stop_clean_3way.parquet`, `predictions_validation_clean_3way.parquet` | DERIVABLE | — |
| Tỷ lệ vỡ nợ nền theo tháng cho cả 2019 | TRAIN_FIT, TRAIN_STOP | nhãn | — | `y_train_fit_v2`, `y_train_stop_v2` | DERIVABLE | Chỉ đọc nhãn |

---

## 6. Khung phân tích sai số

Gọi rủi ro dự báo là R(p̂) = E_{P_val}[ℓ(Y, p̂(X))], ước lượng bằng LogLoss trên S_val; tương tự cho Brier. Các nguồn sai số dưới đây là **khung khái niệm**. Chỉ một số thành phần có phép phân rã hợp lệ (xem D5).

### D1. Sai số mô hình (approximation và representation)

- **Mất thông tin do biểu diễn:** π_i → π_φ(x_i). Gold tổng hợp dữ liệu đa bảng và lịch sử thành 134 cột (count, mean, max, ratio), làm mất thứ tự, khoảng cách thời gian và tương tác giữa các bản ghi.
  - Bằng chứng gián tiếp (VERIFIED, chỉ mô tả): thêm biểu diễn giàu hơn làm AUC VALIDATION tăng từ 0,7758 (V5) lên 0,8137 (P2 `lgbm_p2_seq`, +depth-2 + chuỗi) và 0,8227 (E08 ensemble).
  - Điều này cho thấy φ của V5 bỏ sót tín hiệu khai thác được. Nó không chứng minh π_φ của P2 gần π.
  - Lưu ý: so sánh này lẫn cả khác biệt về tập biến, nên không tách được riêng phần "mất thông tin".
- **Hồ sơ mỏng (thin-file):** nhóm không có lịch sử có hiệu năng thấp hơn rõ rệt: P2 NO_HISTORY_TOTAL AUC 0,7132 so với 0,8173 (`p2_e09_bureau_depth2_audit.md:126-132`); TASK 02 NO_D01_HISTORY: A 0,7601. Với nhóm này, giới hạn nằm ở thông tin, không phải ở năng lực mô hình (HYPOTHESIS có cơ sở).
- **Misspecification:**
  - Cây tăng cường xấp xỉ hàm từng mảnh. Các mô hình khác lớp (TabM, CatBoost) cho AUC VALIDATION tương đương (0,7685–0,7785), nên trên cùng φ thì sai số xấp xỉ giữa các lớp mô hình là nhỏ so với khác biệt do φ (VERIFIED, mô tả).
  - Platt giả định quan hệ logit tuyến tính giữa s và Y; giả định này chưa được kiểm định (calibration slope là DERIVABLE).
- **Giả định về ngày:** khả năng so sánh ngày đã biến đổi với `date_decision` từng được ghi là UNVERIFIED (`docs/temporal_assumptions.md:10-13`). Bộ lọc `< T0` của Gold dựa trên giả định này.

### D2. Sai số tham số (estimation)

| Nguồn | Hiện trạng | Phân loại |
|---|---|---|
| Ước lượng θ từ mẫu hữu hạn (828.906 dòng; ~36 nghìn ca vỡ nợ nếu tỷ lệ khoảng 4%; số chính xác là DERIVABLE) | Không đo | UNAVAILABLE nếu không fit lại |
| Chọn hyperparameter | 10 lần thử, AUC TRAIN_STOP 0,76944–0,77238 (rải 0,0029). Chọn và đánh giá trên cùng S_stop nên có chệch lạc quan (winner's curse) | VERIFIED (độ rải); chệch: HYPOTHESIS |
| Early stopping | M̂ chọn trên S_stop, cùng tập với hiệu chỉnh | VERIFIED (thiết kế) |
| Trần 400 cây | V5 393/400; B, B_R, C, P2 và 6/10 lần thử tuning đều chạm 400, nên M̂ có thể bị cắt cụt | VERIFIED (chạm trần); ảnh hưởng: HYPOTHESIS |
| Tham số Platt ψ̂ | Một ước lượng điểm, không có SE | DERIVABLE |
| Độ nhạy theo seed | LightGBM V5: một seed (`random_state=42`, có subsample và colsample nên sẽ khác nhau giữa các seed). Proxy: TabM std VAL 0,0016; CatBoost 3 seed VAL 0,76836–0,76852 | V5: UNAVAILABLE; proxy: VERIFIED |
| Bất định thống kê của chỉ số | Đã có CI DeLong cho ΔAUC và bootstrap CI cho ΔStability; còn thiếu CI cho calibration | Một phần VERIFIED, còn lại DERIVABLE |

**Không được khẳng định** rằng dự án đã đo riêng được sai số tham số của V5.

### D3. Sai số và giới hạn dữ liệu (tận dụng TASK 02)

- **Temporal leakage:** 4 predictor CONFIRMED chứa sự kiện sau T0 (≤ 14 ngày), chiếm 9,38% gain của V5 (audit R-P0-02). Ĩ ≠ 𝓘.
- **Ablation A/A_repro/B/B_R/C (VALIDATION, chỉ mô tả):**
  - A_repro tái lập A tuyệt đối (max |Δ| = 0).
  - ΔAUC B−A = −0,0029, CI [−0,0041; −0,0017].
  - B_R−B = +0,0005, p = 0,20.
  - C−B_R = −0,0123.
  - Calibration tổng thể gần như không đổi (ECE 0,0059–0,0062).
  - Ở nhóm REJECT_GT_T0, PD trung bình của A là 0,0814 so với 0,0727 của B (tỷ lệ vỡ nợ thực tế 0,1071).
  - Không diễn giải các chênh lệch này là tác động nhân quả của leakage. Lý do: (i) 4 biến mang cả tín hiệu hợp lệ trước T0; (ii) B, B_R, C chạm trần 400 cây; (iii) chỉ có một seed.
- **18 biến UNRESOLVED** và **102 predictor ngoài `static_0`** chưa được đánh giá lại; không có availability timestamp.
- **Selection bias:** dữ liệu chỉ gồm hồ sơ có nhãn trong mẫu của nhà cung cấp; không có thông tin về hồ sơ bị từ chối hay chưa được giải ngân (reject inference). Mức độ chệch: UNAVAILABLE.
- **Missingness và coverage:** 32 biến HIGH_NULL; 5 biến thuế TIME_EXTINCT với độ phủ bằng 0 từ 2019-10 (R-P0-01), CSI tới 4,45. Missingness mang thông tin (MNAR) và được LightGBM xử lý qua nhánh NaN.

### D4. Temporal distribution shift

| Loại | Quan sát (VERIFIED) | Nguyên nhân |
|---|---|---|
| Base-rate shift | ȳ: TRAIN_STOP 3,51% → VAL 4,37% (+24,6%) → TEST 2,20%; theo tháng VAL: 4,08 / 4,68 / 4,56 / 2,04% | HYPOTHESIS: biến động vĩ mô (đầu 2020), hoặc label chưa trưởng thành ở cuối kỳ (2020-04 và cuối TEST). LOCKBOX có phân tích độ nhạy "bỏ 30 ngày cuối" (`lockbox_final_report.md:58`), nhưng nguyên nhân vẫn chưa được xác minh |
| Feature shift | CSI TRAIN_FIT→VAL: 10 critical (chủ yếu thuế), mean 0,1848 | Riêng nhóm thuế: thay đổi cách thu thập dữ liệu (R-P0-01, VERIFIED ở mức độ phủ) |
| Score shift | PSI bên trong VAL theo tháng ≤ 0,038 (ổn định) | Giữa TRAIN và VAL: DERIVABLE |
| Calibration drift | Sau Platt, VAL dự báo thấp (−9,9% / −16,0% / −14,4%), TEST dự báo cao (3,07% so với 2,20%) | Kết hợp base-rate shift và ψ cố định từ 2019. Hướng drift đảo chiều giữa VAL và TEST |
| Concept drift (P(Y∣X)) | Chưa tách được khỏi các loại shift trên | UNAVAILABLE nếu không có thiết kế riêng |

### D5. Giới hạn của phân rã sai số

- **Hợp lệ và DERIVABLE:**
  - Phân rã Murphy của Brier: BS = REL − RES + UNC (xấp xỉ theo bin).
  - Phân rã log-loss thành calibration loss + refinement loss (cũng theo bin).
  - Chênh lệch LogLoss/Brier trước và sau Platt (đã có ở E02).
  - Chênh lệch giữa các cấu hình lồng nhau (TASK 02), nhưng chỉ ở mức mô tả.
- **Không hợp lệ với dữ liệu hiện có:** phân rã cộng tính R = Bayes risk + approximation + estimation + shift kèm tỷ lệ phần trăm đóng góp. Lý do: π không quan sát được; chỉ có một seed và một lần fit; shift và concept drift bị lẫn vào nhau. Không đưa ra tỷ lệ % đóng góp của từng nguồn sai số.
- **Bất định không thể loại bỏ:** về nguyên tắc tồn tại (UNC trong Murphy là phương sai Bernoulli của ȳ, đo được), nhưng phần Bayes risk dưới 𝓘 thì không đo được.

---

## 7. Evidence gap matrix

| # | Nội dung | Phân loại | Phương án | Lý do |
|---|---|---|---|---|
| G1 | Định nghĩa target, horizon H | UNAVAILABLE | (3) Ghi nhận giới hạn | Không có trong tài liệu nguồn hay trong repo |
| G2 | Ký hiệu và phát biểu bài toán | VERIFIED (từ code) | (1) | §2–§3 |
| G3 | AUC, AP, LogLoss, Brier, ECE trên VAL | VERIFIED | (1) | E02, TASK 02 |
| G4 | CI cho ECE, AP, LogLoss, gap theo tháng | DERIVABLE | (2) Bootstrap trên prediction đã có | Đủ dữ liệu |
| G5 | Reliability diagram + phân rã Murphy | DERIVABLE | (2) | Đủ dữ liệu |
| G6 | Calibration slope / intercept | DERIVABLE | (2) | Chỉ chẩn đoán |
| G7 | Sai số tham số của Platt (A, B) và truyền sang PD | DERIVABLE | (2) Fisher information hoặc bootstrap trên TRAIN_STOP | Không cần fit lại mô hình |
| G8 | Độ nhạy seed của V5 | UNAVAILABLE | (3); chỉ đề xuất thí nghiệm mới (03D) nếu Human cần | Cần fit mới, tức cần ngoại lệ DEC (`DEC-FINAL-TEST-001`) |
| G9 | Ảnh hưởng của trần 400 cây | HYPOTHESIS | (3); 03D tùy chọn | Cần fit mới |
| G10 | Độ nhạy hyperparameter | VERIFIED một phần | (1) Dùng 10 lần thử tuning | Chỉ trên TRAIN_STOP |
| G11 | Score PSI TRAIN_STOP → VAL; tỷ lệ vỡ nợ nền theo tháng 2019 | DERIVABLE | (2) | Prediction và nhãn đã có |
| G12 | Nguyên nhân calibration drift | HYPOTHESIS | (3) | Không có biến vĩ mô hay ngày trưởng thành của nhãn |
| G13 | Confusion matrix tại ngưỡng tier | DERIVABLE (số liệu); cơ sở ngưỡng: UNAVAILABLE | (2) và ghi rõ ngưỡng là hằng số chính sách | `policy_guardrails.py:12-13` |
| G14 | Hiệu năng theo nhóm khách hàng | VERIFIED | (1); CI là DERIVABLE | TASK 02, P2, LOCKBOX |
| G15 | Tác động nhân quả của leakage | UNAVAILABLE | (3) | Ablation chỉ mô tả |
| G16 | Selection bias / reject inference | UNAVAILABLE | (3) | Không có dữ liệu bị từ chối |
| G17 | Kiểm định độc lập mới trên TEST | UNAVAILABLE | (3) | TEST đã khóa sổ một lần |
| G18 | Đối chiếu công thức E08 với GATv2 | VERIFIED (khác biệt) | (1) Ghi rõ | `hetero_gnn_e08.py:484-489` |

---

## 8. Đề xuất PLAN tối thiểu

### TASK 03B — Chẩn đoán DERIVABLE (không fit, không scoring, không đọc TEST)

- **Đầu vào chỉ đọc:**
  - `models/challenger_v5/predictions_{train_stop,validation}_clean_3way.parquet`
  - `calibrated/*`
  - `models/challenger_v5/pit_remediation/*/predictions_*.parquet`
  - `y_*_v2` (chỉ nhãn và ngày)
  - Tùy chọn: prediction VAL của `sr11_7_clean`, `depth2`, `hetero_gnn`
- **Đầu ra:**
  1. Reliability diagram (10 bin phân vị) kèm CI bootstrap; CI của ECE, AP, LogLoss và Brier (G4–G5).
  2. Phân rã Murphy của Brier cho V5 raw/cal và A/B/B_R/C (G5).
  3. Calibration slope và intercept trên VAL, chỉ để chẩn đoán (G6).
  4. SE của Platt (A, B) qua Fisher information và bootstrap trên TRAIN_STOP, kèm dải PD tương ứng (G7).
  5. Score PSI TRAIN_STOP → VAL; tỷ lệ vỡ nợ nền theo tháng 2019-01..2020-04; mean PD so với ȳ theo tháng, kèm CI (G11).
  6. Confusion matrix và tỷ lệ vỡ nợ theo tier tại ngưỡng 0,03 / 0,08 / 0,15 trên VAL, ghi rõ ngưỡng là hằng số chính sách (G13).
- **Ràng buộc đề xuất:** bootstrap seed cố định, số lần lặp B đăng ký trước; nhãn POST-LOCKBOX EXPLORATORY; không chọn mô hình.
- **Ước lượng:** vài phút CPU, dưới 2 GB.

### TASK 03C — Văn bản (không chạy gì)

- Chương mô hình toán học (§2–§4 của báo cáo này).
- Chương phân tích sai số (§6), dùng số liệu của 03B.
- Bảng "khẳng định được phép" (§10).

### TASK 03D — Tùy chọn, chỉ khi Human yêu cầu

- Thí nghiệm sai số tham số cho LightGBM V5: nhiều seed (ví dụ 5) và trần cây {400, 800}, trên TRAIN_FIT, đánh giá trên TRAIN_STOP và VAL.
- Lý do cần: G8 và G9 không thể suy ra từ artifact hiện có.
- Điều kiện: plan tiền đăng ký và một DEC ngoại lệ mới (giống DEC-EXP-010).
- Khuyến nghị mặc định: **không chạy**; dùng proxy từ TabM và CatBoost, ghi rõ là giới hạn.

---

## 9. Mapping vào luận văn

| Chương / mục | Nội dung | Nguồn |
|---|---|---|
| Ch.1 Bài toán thực tế | Hỗ trợ quyết định tín dụng, Maker–Checker, T0 | PRODUCT, API |
| Ch.2.1 Mô hình toán học | §2 ký hiệu, §3 phát biểu bài toán, π, π_φ, s, p̂ | Báo cáo này |
| Ch.2.2 Phương pháp | §4: V5 và Platt chi tiết; bảng challenger | Code đã dẫn |
| Ch.3 Dữ liệu & PIT | Split, Ĩ ≠ 𝓘, R-P0-01, R-P0-02 | Audit P0, R-P0-02 |
| Ch.4 Thực nghiệm | E01–E10, TASK 02 (A/B/B_R/C) | `reports/experiments/*` |
| Ch.5 So sánh dự báo với thực tế | §5, cộng kết quả 03B | E02, TASK 02, 03B |
| Ch.6 Phân tích sai số | §6, D1–D5 | Báo cáo này + 03B |
| Ch.7 Khả năng áp dụng | Calibration drift, ngưỡng chính sách, giới hạn LOCKBOX | Báo cáo LOCKBOX |
| Phụ lục | Bảng gap §7, các SHA | |

---

## 10. Khẳng định khi báo cáo với giảng viên

**Được phép:**

1. "V5 là LightGBM 134 biến. Xác suất được hiệu chỉnh bằng logistic recalibration (Platt) fit trên TRAIN_STOP; p̂ là ước lượng PD, không phải PD thật."
2. "Trên VALIDATION (2020-01..04), V5 sau Platt có AUC 0,7758 và ECE 0,0059, nhưng dự báo thấp hơn tỷ lệ vỡ nợ thực tế 10–16% trong các tháng 2020-01..03."
3. "Trên LOCKBOX TEST (đánh giá một lần), V5 có AUC 0,8056, PD trung bình 3,07% so với tỷ lệ vỡ nợ 2,20%. Hướng sai lệch calibration đảo chiều so với VALIDATION."
4. "Dự án phát hiện 4 predictor chứa thông tin sau T0. Bỏ chúng làm AUC VALIDATION giảm 0,0029 (mô tả, Holm p ≈ 1e-5). Mọi số liệu đã công bố của V5, P2 và E08 đều bao gồm 4 predictor này."
5. "Biểu diễn đa bảng giàu hơn (P2, E08) gắn với AUC VALIDATION cao hơn. Đây là quan sát mô tả, không tách được nguồn."
6. "Độ dao động theo seed của TabM và CatBoost nhỏ (std AUC khoảng 0,001–0,002); với V5 thì chưa được đo."

**Không được phép:**

1. "Target là vỡ nợ trong 12 tháng" (hay bất kỳ horizon nào).
2. "Calibrated PD là xác suất vỡ nợ thật" hoặc "mô hình đã được hiệu chỉnh tốt trên mọi giai đoạn".
3. "Leakage làm AUC tăng 0,0029" (diễn giải nhân quả).
4. "Mô hình đã chứng nhận PIT", hoặc "C là cận dưới hiệu năng".
5. "Sai số tham số của V5 đã được định lượng", hoặc bất kỳ tỷ lệ % đóng góp của từng nguồn sai số.
6. "Drift do COVID gây ra" (chưa xác minh).
7. "E08 dùng GATv2 nguyên bản."
8. "Ngưỡng 0,03 / 0,15 được tối ưu theo chi phí."
9. "Kết quả trên VALIDATION là đánh giá không chệch". VALIDATION đã được xem nhiều lần, và TRAIN_STOP được dùng chung cho tuning, early stopping và calibration.
10. "TEST chưa từng bị quét vật lý." Chỉ được nói: không thấy truy cập logic hay sử dụng TEST.

---

**READY_FOR_TASK_03_SCOPE_APPROVAL**
