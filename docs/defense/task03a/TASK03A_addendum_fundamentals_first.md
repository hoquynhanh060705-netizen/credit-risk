# TASK 03A — Addendum: Fundamentals First

- Ngày: 2026-12-08. Bổ sung cho `TASK03A_math_formulation_error_analysis.md` (§8 PLAN và §9 mapping). Vẫn read-only.
- Nguyên tắc:
  1. Đi từ nền tảng đến nâng cao.
  2. Mỗi chủ đề tách hai lớp: **[LT] lý thuyết chung** và **[DA] những gì dự án thực sự triển khai và kiểm chứng**.
  3. Không thêm chỉ số hoặc mô hình nào vào hệ thống chỉ vì chúng có trong chương lý thuyết. Mọi con số minh họa tính thêm (03B) là phân tích ngoại tuyến, không phải chỉ số của hệ thống.
  4. Không dùng toán học vượt quá mức cần để hiểu.

---

## 1. Phân loại chủ đề nền tảng theo mức độ hiện diện trong dự án

Nhãn:
- **USED-V5**: dùng trong huấn luyện hoặc đánh giá dòng V5 và các challenger.
- **LIBRARY**: cơ chế bên trong thư viện (LightGBM, scikit-learn), dự án dùng gián tiếp.
- **HISTORICAL-V2**: chỉ có trong pipeline V2 cũ (`src/credit_risk/baseline.py`), không thuộc dòng V5.
- **THEORY-ONLY**: không có trong dự án.
- **DERIVABLE**: tính được từ artifact hiện có.

| Chủ đề | Nhãn | Vị trí trong dự án | Số liệu thật để đối chiếu |
|---|---|---|---|
| Xác suất có điều kiện, Bernoulli | USED-V5 (ngầm định) | Mọi mô hình dự báo P(Y=1 ∣ x); log-loss là −log-likelihood Bernoulli | Tỷ lệ vỡ nợ nền ȳ_val = 9.913/226.794 = 4,371% |
| Phân loại nhị phân và dự báo xác suất | USED-V5 | Đầu ra là xác suất; phân hạng tier là bước chính sách tách rời (`api/repository.py:515-526`) | Ngưỡng 0,03 / 0,08 / 0,15 (`api/policy_guardrails.py:12-13`) |
| Confusion matrix | HISTORICAL-V2; dòng V5: DERIVABLE | `baseline.py:410-419` (ngưỡng tối đa F1 trên VALIDATION, `baseline.py:304-309`) | V5: chưa có |
| Accuracy | THEORY-ONLY (V5) | Không tính ở đâu | Bộ phân loại "luôn = 0" đạt 95,63% trên VALIDATION (nghịch lý accuracy) |
| Precision, Recall, F1 | HISTORICAL-V2; dòng V5: DERIVABLE | `baseline.py:416-419` | — |
| Precision@top-k / top-10% capture | USED (LOCKBOX) | `lockbox/evaluate.py:194` | TEST: V5 top-10% capture 0,4558 |
| Specificity | THEORY-ONLY; DERIVABLE | — | — |
| ROC-AUC | USED-V5 (chỉ số chính) | `mlops/metrics.py:62`; `v5_pit_remediation.py:241` | VALIDATION 0,775809; TEST 0,805574 |
| Gini = 2·AUC − 1 | USED-V5 | `mlops/metrics.py:65` | 0,551619 |
| KS | USED-V5 | `mlops/metrics.py:71-74` (`ks_2samp`) | 0,412147 (`metrics_clean_3way.json`) |
| PR-AUC / AP | USED-V5; **tên "pr_auc" trong dự án là AP** | `train_v5.py:164`, `benchmark.py:119` dùng `average_precision_score` | 0,155437 |
| Maximum Likelihood | USED-V5 (ngầm định) | Log-loss của LightGBM; Platt = MLE logistic (`calibration.py:96`) | — |
| Log Loss | USED-V5 (mục tiêu huấn luyện và chỉ số) | LightGBM `binary_logloss`; `calibration.py:212` (kẹp [1e-6, 1−1e-6]) | 0,158245 raw → 0,157771 Platt |
| Brier Score | USED-V5 | `calibration.py:207` | 0,039443 → 0,039393 |
| Calibration (mean PD so với thực tế, decile, theo tháng) | USED-V5 | `calibration.py:276-311`; audit TASK 02 §5–§6 | 2020-02: PD 3,93% so với thực tế 4,68% |
| ECE | USED-V5; **bin chia theo phân vị (equal-count)**, khác bản equal-width phổ biến | `calibration.py:217-249` | 0,008047 → 0,005903 |
| Logistic Regression | USED-V5 (chỉ trong Platt và stacking, không làm mô hình chính) | `calibration.py:96`; `ensemble.py:100` | A = 0,9805, B = 0,0133 |
| Decision Tree | LIBRARY (base learner của LightGBM) | — | num_leaves 45, min_child_samples 200 |
| Gradient Boosting | LIBRARY + USED-V5 | `train_v5.py:148-155` | 393 cây, lr 0,04 |
| LightGBM | USED-V5 | `training_config_clean_3way.json` | — |
| Train/Validation/Test theo thời gian | USED-V5 | `CLAUDE.md` §3 | 54,30% / 15,84% / 14,86% / 15,00% |
| Overfitting, early stopping, regularization | USED-V5 | Patience 30; reg_alpha 5,089; reg_lambda 0,811 | TRAIN_STOP AUC 0,7747 so với VALIDATION 0,7758 (không thấy khoảng cách lớn) |
| Tham số và hyperparameter | USED-V5 | `tuner.py:46-58`; `reports/tuning/hyperparameter_tuning_results.json` | 10 lần thử: AUC 0,76944–0,77238 |
| Sai số mô hình và sai số tham số | Khung khái niệm; đo được một phần | Báo cáo chính §6 | Xem gap G7–G9 |

---

## 2. Ví dụ tính tay dùng xuyên suốt (đã kiểm chứng bằng hàm của dự án)

Tám hồ sơ giả định, mỗi hồ sơ có PD dự báo p và kết cục y:

| i | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| p | 0,05 | 0,10 | 0,20 | 0,30 | 0,40 | 0,60 | 0,70 | 0,90 |
| y | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 1 |

Có 3 hồ sơ vỡ nợ và 5 hồ sơ không vỡ nợ, ȳ = 3/8 = 0,375; PD trung bình p̄ = 0,40625.

| Chỉ số | Cách tính tay | Kết quả | Kiểm chứng |
|---|---|---|---|
| Confusion matrix @0,5 | Dự báo 1 cho i = 6, 7, 8 | TP 2, FP 1, FN 1, TN 4 | sklearn |
| Accuracy | (2+4)/8 | 0,75 | |
| Precision | 2/(2+1) | 0,667 | |
| Recall (Sensitivity) | 2/(2+1) | 0,667 | |
| Specificity | 4/(4+1) | 0,80 | |
| F1 | 2·P·R/(P+R) | 0,667 | |
| ROC-AUC | Số cặp (vỡ nợ, không vỡ nợ) mà p của ca vỡ nợ lớn hơn: 2 + 4 + 5 = 11 trên 15 cặp | 0,7333 | `compute_credit_risk_metrics` |
| Gini | 2·0,7333 − 1 | 0,4667 | idem |
| KS | max theo ngưỡng của chênh lệch giữa hai hàm phân phối tích lũy | 0,4667 | idem |
| AP | Trung bình precision tại vị trí của mỗi ca vỡ nợ khi xếp p giảm dần: (1/1 + 2/3 + 3/6)/3 | 0,7222 | sklearn |
| Log Loss | Trung bình −[y ln p + (1−y) ln(1−p)]; lớn nhất ở i = 3 (1,6094: vỡ nợ nhưng p = 0,2) và i = 7 (1,2040) | 0,5567 | sklearn / `calibration.py` |
| Brier | Trung bình (p − y)²; i = 3 đóng góp 0,64 | 0,1953 | idem |
| ECE (2 bin phân vị) | Bin thấp: p̄ = 0,1625, ȳ = 0,25. Bin cao: p̄ = 0,65, ȳ = 0,50. ECE = ½·0,0875 + ½·0,15 | 0,11875 | `compute_ece(y, p, 2)` |
| MLE của mô hình hằng | Cực đại L(q) = q³(1−q)⁵, được q̂ = 3/8 | LogLoss 0,6616 > 0,5567 | Mô hình có thông tin tốt hơn mô hình hằng |

**Một bước Gradient Boosting với log-loss** (minh họa cơ chế của LightGBM; công thức giá trị lá là hành vi của thư viện):

- Khởi tạo F0 = logit(ȳ) = ln(3/5) = −0,5108, nên mọi xác suất ban đầu bằng 0,375.
- Gradient g_i = p_i − y_i; Hessian h_i = p_i(1 − p_i) = 0,2344.
- Tách theo một biến x có cùng thứ tự với p:
  - Nhánh trái (x < 0,5, 5 hồ sơ): G = 0,875, H = 1,1719, giá trị lá w = −G/(H + λ₂) = −0,7467 (λ₂ = 0) hoặc −0,4029 (λ₂ = 1).
  - Nhánh phải (3 hồ sơ): G = −0,875, H = 0,7031, w = +1,2444.
- Với learning rate η = 0,1, xác suất chuyển thành 0,3577 (trái) và 0,4046 (phải).
- Ý nghĩa: L2 kéo giá trị lá về 0; L1 (reg_alpha) trừ ngưỡng vào |G| trước khi chia; η làm chậm quá trình học.

**Nghịch lý Accuracy với số liệu thật (VALIDATION):**
- Bộ phân loại "luôn dự báo không vỡ nợ" đạt accuracy 95,63% nhưng recall bằng 0.
- Dự báo hằng PD = ȳ_val có Brier 0,041799 và LogLoss 0,179558.
- So với mốc đó, V5 sau Platt giảm Brier 5,76% (Brier skill score) và giảm LogLoss 12,13%.
- Hai mốc này dùng ȳ của chính VALIDATION (mốc "oracle"), nên chỉ dùng để giải thích, không dùng làm benchmark.
- Bài học cho hội đồng: Brier khoảng 0,039 trông rất nhỏ nhưng phải so với mốc 0,0418, không phải với 0.

---

## 3. Khung 10 mục cho từng chủ đề (lõi nội dung cho TASK 03C)

Các thẻ dưới đây là nội dung cốt lõi. 03C sẽ mở rộng thành văn bản luận văn theo đúng thứ tự 10 mục mà Human yêu cầu.

### 3.1. Xác suất có điều kiện và Bernoulli
- **[LT]** Y ∈ {0,1}, Y ∣ X = x ~ Bernoulli(π(x)), với P(Y=1 ∣ x) = π(x). Kỳ vọng E[Y ∣ x] = π(x) và phương sai π(1−π).
- **Bài toán giải quyết:** rủi ro của từng hồ sơ là một xác suất, không phải nhãn chắc chắn.
- **Ví dụ:** ȳ = 3/8.
- **[DA]** π không quan sát được. Dự án chỉ có p̂ (ước lượng) và y (một lần quan sát Bernoulli). Không có định nghĩa target và horizon (gap G1).
- **Hiểu nhầm thường gặp:**
  - "PD 3% nghĩa là khách này vỡ nợ 3%." Đúng hơn: trong nhóm hồ sơ có PD khoảng 3%, khoảng 3% sẽ vỡ nợ nếu mô hình được hiệu chỉnh tốt.
  - "y = 1 chứng tỏ PD đã sai." Không đúng: một kết cục đơn lẻ không bác bỏ được một xác suất.

### 3.2. Phân loại nhị phân và dự báo xác suất
- **[LT]** Bộ phân loại = ngưỡng t áp lên điểm số: ŷ = 1{p ≥ t}. Dự báo xác suất giữ nguyên p.
- **[DA]** Mô hình chỉ xuất ra p̂. Việc phân hạng là chính sách nằm ngoài mô hình, với ngưỡng 0,03 / 0,08 / 0,15. Không có tài liệu cơ sở cho các ngưỡng này.
- **Câu hỏi phản biện:** "Vì sao không tối ưu accuracy?" Vì dữ liệu mất cân bằng (4,37%) và chi phí của FN (cho vay khách sẽ vỡ nợ) khác FP (từ chối khách tốt). Dự án chưa có ma trận chi phí, nên không được nói ngưỡng là tối ưu.

### 3.3. Confusion matrix, Accuracy, Precision, Recall, Specificity, F1
- **[LT]** Định nghĩa trên TP/FP/FN/TN. Ví dụ tay ở §2.
- **Đặc điểm:**
  - Phụ thuộc ngưỡng t.
  - Accuracy bị chi phối bởi lớp đa số.
  - Precision phụ thuộc tỷ lệ vỡ nợ nền.
  - Recall và Specificity không phụ thuộc tỷ lệ nền.
  - F1 bỏ qua TN.
- **[DA]** Dòng V5 **không** dùng các chỉ số này để chọn mô hình. Pipeline V2 cũ có (ngưỡng tối đa F1 trên VALIDATION, `baseline.py:304-309`). Đề xuất 03B chỉ tính minh họa tại ngưỡng tier, và ghi rõ đây là ngưỡng chính sách.
- **Hiểu nhầm thường gặp:** "Accuracy 95% là mô hình tốt" (xem nghịch lý accuracy ở §2).

### 3.4. ROC-AUC, Gini, KS
- **[LT]**
  - ROC là đường (FPR(t), TPR(t)) khi t chạy hết các ngưỡng.
  - AUC = P(p_vỡ nợ > p_không vỡ nợ), cặp hòa tính ½ (thống kê Mann–Whitney).
  - Gini = 2·AUC − 1. Trong credit scoring, Gini trùng với Accuracy Ratio.
  - KS = max_t |F₁(t) − F₀(t)|.
- **Ý nghĩa:** chỉ đo khả năng **xếp hạng**. AUC không đổi dưới mọi biến đổi tăng chặt, kể cả Platt với A > 0 (E02: ΔAUC = 0).
- **[DA]** Đây là chỉ số chính: VALIDATION 0,7758, TEST 0,8056.
- **Câu hỏi phản biện:** "AUC cao có nghĩa PD chính xác không?" Không. AUC không phản ánh calibration: V5 có AUC 0,78 nhưng dự báo thấp 10–16% theo tháng trên VALIDATION.

### 3.5. PR-AUC và Average Precision
- **[LT]** Đường Precision–Recall. AP = Σ_k (R_k − R_{k−1})·P_k (dạng bậc thang). PR-AUC tính bằng hình thang thì khác AP.
- **Mốc ngẫu nhiên:** AP ≈ ȳ = 0,0437, không phải 0,5.
- **[DA]** Trường `pr_auc` của dự án **thực chất là AP** (`average_precision_score`). V5 đạt 0,155, gấp khoảng 3,6 lần mốc ngẫu nhiên.
- **Hiểu nhầm thường gặp:** so sánh AP giữa hai tập có tỷ lệ vỡ nợ nền khác nhau (VALIDATION 4,37% so với TEST 2,20%: AP 0,155 so với 0,120 không so sánh trực tiếp được).

### 3.6. Maximum Likelihood và Log Loss
- **[LT]**
  - Likelihood Bernoulli L = Π p_i^{y_i}(1−p_i)^{1−y_i}. Log-loss = −(1/n)·log L.
  - Tối thiểu log-loss tương đương cực đại likelihood.
  - Log-loss là quy tắc chấm điểm chặt (strictly proper scoring rule): kỳ vọng đạt nhỏ nhất khi p = π.
- **Ví dụ:** §2 (q̂ = 3/8; hồ sơ i = 3 bị phạt nặng nhất).
- **[DA]** Đây là mục tiêu huấn luyện của LightGBM, TabM, GRU và Platt. Tiêu chí early stopping là log-loss trên TRAIN_STOP. Dự án kẹp p vào [1e-6, 1−1e-6].
- **Nhược điểm:** rất nhạy với dự báo tự tin mà sai. Không trực quan bằng AUC.

### 3.7. Brier Score, Calibration, ECE
- **[LT]**
  - Brier = trung bình (p − y)². Cũng là quy tắc chấm điểm chặt.
  - Phân rã Murphy: Brier = REL − RES + UNC.
  - Calibration hoàn hảo: E[Y ∣ p̂ = q] = q.
  - Reliability diagram vẽ tỷ lệ vỡ nợ thực tế theo từng nhóm p̂.
  - ECE = Σ_b (n_b/n)·|ȳ_b − p̄_b|.
- **[DA]**
  - ECE dùng bin phân vị (equal-count), 10 bin.
  - Calibration được kiểm tra theo tháng và theo decile.
  - Phân rã Murphy và CI của ECE là DERIVABLE (03B).
- **Hiểu nhầm thường gặp:**
  - "ECE nhỏ thì mọi nhóm đều được hiệu chỉnh tốt." Không đúng: các tháng 2020-02/03 vẫn lệch khoảng 15%.
  - "Brier nhỏ là tốt." Phải so với mốc ȳ(1−ȳ) (§2).
  - Giá trị ECE thay đổi theo số bin và cách chia bin.

### 3.8. Logistic Regression
- **[LT]** logit P(Y=1 ∣ z) = β₀ + βᵀz; ước lượng bằng MLE; hệ số được diễn giải theo odds-ratio.
- **[DA]** Chỉ dùng làm bộ hiệu chỉnh (Platt, z = logit s, A = 0,98 ≈ 1) và làm stacker (β > 0). Dự án **không** có mô hình logistic scorecard làm baseline trong dòng V5.
- **Câu hỏi phản biện:** "Sao không dùng logistic như ngân hàng truyền thống?" Câu trả lời phải dựa trên bằng chứng có thật. Dòng V5 không có phép so sánh trực tiếp; đây là một giới hạn, không được tự tạo kết quả.

### 3.9. Decision Tree, Gradient Boosting, LightGBM
- **[LT]**
  - Cây chia không gian biến thành các vùng và gán một giá trị cho mỗi vùng.
  - Boosting cộng dồn: F_m = F_{m−1} + η·h_m, trong đó h_m xấp xỉ gradient âm của loss.
  - Phiên bản bậc hai cho giá trị lá w* = −G/(H + λ).
  - LightGBM thêm: histogram, mọc cây theo lá (leaf-wise), xử lý NaN bằng một nhánh riêng, categorical gốc.
- **Ví dụ:** một bước boosting ở §2.
- **[DA]** 393 cây, lr 0,04, 45 lá, min_child_samples 200, L1 5,089, L2 0,811, subsample 0,78, colsample 0,88.
- **Lý do chọn trong credit risk:** dữ liệu bảng không đồng nhất, nhiều giá trị thiếu (mang thông tin), quan hệ phi tuyến, huấn luyện nhanh trên 16 GB RAM.
- **Câu hỏi phản biện:** "Hộp đen?" Dự án có SHAP và reason codes ở API, và biến thể SR11-7 có ràng buộc đơn điệu (`v5_sr11_7_clean.py:28-32`).

### 3.10. Train/Validation/Test, overfitting, tham số và hyperparameter
- **[LT]**
  - Tham số θ học từ dữ liệu. Hyperparameter λ được chọn bên ngoài quá trình học.
  - Overfitting: lỗi trên dữ liệu huấn luyện thấp nhưng tổng quát kém.
  - Tập kiểm tra phải chưa từng được dùng để ra quyết định.
- **[DA]**
  - Chia theo thời gian, không chia ngẫu nhiên (G14).
  - TRAIN_STOP được dùng ba lần: chọn λ, early stopping, Platt.
  - VALIDATION đã được xem nhiều lần.
  - TEST chỉ dùng một lần (LOCKBOX).
- **Hiểu nhầm thường gặp:** "VALIDATION là ước lượng không chệch." Không còn đúng sau nhiều thí nghiệm dùng chung tập này.

### 3.11. Sai số mô hình và sai số tham số
- **[LT]**
  - Sai số xấp xỉ: lớp mô hình không chứa π.
  - Sai số ước lượng: mẫu hữu hạn, phụ thuộc seed và λ.
  - Bất định không thể loại bỏ (Bernoulli).
  - Shift: phân phối thay đổi theo thời gian.
- **[DA]** Báo cáo chính §6 và gap G7–G9. Không được đưa ra tỷ lệ % đóng góp của từng nguồn sai số.

---

## 4. Thứ tự chương đề xuất (thay §9 của báo cáo chính)

| Phần | Nội dung | Ghi chú |
|---|---|---|
| I. Nền tảng | 3.1 → 3.11, mỗi chủ đề đủ 10 mục, dùng ví dụ §2 | Chỉ [LT] + một đoạn [DA] ngắn |
| II. Bài toán và dữ liệu | Ký hiệu (báo cáo chính §2–§3), T0, đa bảng, PIT, split, R-P0-01/02 | |
| III. Mô hình của dự án | V5 + Platt chi tiết; bảng đối chiếu implementation (báo cáo chính §4) | |
| IV. So sánh dự báo với thực tế | Evidence inventory + kết quả 03B | Tách raw và cal; tách các split |
| V. Phân tích sai số | D1–D5 | |
| VI. Phương pháp nâng cao | DeLong, Holm, CatBoost, TabM, PLE, GRU, CoLES, "additive attention kiểu GATv2", stacking | Chỉ trình bày sau phần I |
| VII. Khả năng áp dụng | Drift calibration, ngưỡng chính sách, LOCKBOX, giới hạn | |

---

## 5. Điều chỉnh phạm vi TASK 03 (thay §8 của báo cáo chính)

- **03B (DERIVABLE, không fit, không scoring, không đọc TEST):** giữ nguyên 6 mục ở §8. Mục 6 (confusion matrix tại ngưỡng tier trên VALIDATION) được mở rộng thành bảng Accuracy / Precision / Recall / Specificity / F1 để minh họa cho Phần I.
  - Đây là phân tích ngoại tuyến cho luận văn; **không** đưa vào API, monitoring hay tiêu chí chọn mô hình.
  - Thêm các mốc tham chiếu: Brier và LogLoss của dự báo hằng, AP ngẫu nhiên = ȳ.
- **03C** tách thành ba phần:
  - 03C-1: Phần I (nền tảng).
  - 03C-2: Phần II–V.
  - 03C-3: Phần VI–VII.
  - Thứ tự viết bắt buộc là 03C-1 trước.
- **03D:** không đổi (tùy chọn, cần DEC mới). Mặc định ghi nhận là giới hạn.

---

## 6. Các ranh giới cần giữ khi viết

1. Mỗi công thức lý thuyết phải đi kèm câu "trong dự án: …", hoặc ghi "không dùng trong dự án".
2. Không gọi AP là "PR-AUC hình thang". Ghi rõ dự án dùng tên `pr_auc` cho AP.
3. Không trình bày ECE equal-width như thể đó là cách dự án tính.
4. Không đưa F1, Accuracy hay ngưỡng tối ưu F1 thành tiêu chí đánh giá V5.
5. Mọi con số ví dụ tay đều là dữ liệu giả định, phải ghi rõ để không nhầm với kết quả thực nghiệm.

**READY_FOR_TASK_03_SCOPE_APPROVAL**
