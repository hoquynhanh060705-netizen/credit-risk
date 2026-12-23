# Kịch bản bảo vệ ĐA2 — Hệ thống hỗ trợ quyết định rủi ro tín dụng

Áp dụng khung của bài "Làm sao để có một buổi bảo vệ luận án tốt?" (Dr Kangabu, <https://drkangabu.substack.com/p/guideline-e-co-mot-bai-thuyet-trinh>): 7 câu hỏi hội đồng cần trả lời, Rule 0 (kể theo logic, không theo thứ tự thí nghiệm), 10 rule, K.I.S.S. Mọi con số dưới đây lấy từ `PROJECT_STATE.md`, `DECISIONS.md`, `reports/lockbox/lockbox_final_report.md`; không thêm số ngoài các nguồn này.

> Giả định: 20 phút trình bày, 14 slide chính (~1,5 phút/slide). Nếu hội đồng cho thời lượng khác, cắt/gộp theo cột "Ưu tiên" ở §3.

---

## 1. Bảy câu trả lời — mỗi câu một dòng (học thuộc ý, không học thuộc chữ)

| # | Câu hỏi của hội đồng | Câu trả lời của đồ án |
|---|---|---|
| 1 | Giải quyết vấn đề gì? | Ước lượng xác suất vỡ nợ (PD) **giữ được độ chính xác khi dữ liệu trôi theo thời gian**, và đưa nó vào quy trình thẩm định có kiểm soát. |
| 2 | Vì sao quan trọng? | AUC đo bằng chia ngẫu nhiên hoặc có rò rỉ tương lai trông đẹp nhưng sai khi triển khai; thẩm định viên không dùng điểm số không có lý do. |
| 3 | Đã làm gì? | Pipeline Bronze→Silver→Gold với biên thời gian `< T0` (PIT cấu trúc; trừ 4 predictor `static_0` đã xác nhận chứa sự kiện sau T0), chia tập theo thời gian, thang thí nghiệm E01–E10, đánh giá Lockbox một lần duy nhất, API + Web UI maker-checker. |
| 4 | Tìm thấy gì? | Trên giai đoạn kiểm tra cuối, đánh giá một lần (229.103 ca, từ 04/2020): ensemble E08 đạt ROC-AUC **0,8546** so với **0,8056** của V5 Clean (Q1 CONFIRMED); biến thể quản trị SR 11-7 không kém V5 (Q2 CONFIRMED). Đây là hiệu năng của pipeline hiện có, chưa phải hiệu năng PIT-clean; mức chênh +0,0490 chưa quy được cho thông tin hợp lệ. |
| 5 | Điều gì không thành công nhưng thú vị? | Biến thuế "tắt" theo thời gian thành biến đại diện thời gian; early stopping thật ra chạm trần; stacking E10 tụt ở nhóm không lịch sử; PD đã hiệu chỉnh vẫn dự báo cao hơn thực tế khi tỷ lệ vỡ nợ giảm. |
| 6 | Đóng góp gì? | Quy trình kiểm soát rò rỉ thời gian (PIT cấu trúc) tái lập được trên một laptop 16 GB; bằng chứng đồ thị hợp đồng tín dụng thêm sức dự báo có ý nghĩa thống kê; khung quản trị đăng ký trước + Lockbox + 4 mắt. |
| 7 | Giới hạn ở đâu? | Một bộ dữ liệu; mô hình đang phục vụ là V5 (không phải E08) vì E08 phục vụ phức tạp; giai đoạn TEST lệch tỷ lệ vỡ nợ (2,20% vs 4,37%); lịch Airflow/cảnh báo chưa kiểm chứng; R-P0-02: 4 predictor CONFIRMED, 18 UNRESOLVED, mọi số liệu đã công bố gồm chúng; PIT Registry, X0 và X0.1 còn PENDING_REVIEW. |

## 2. Mạch chuyện (Rule 0)

> Vì **mô hình tín dụng xuống cấp theo thời gian và dễ bị rò rỉ tương lai** (A), tôi hỏi: *có thể xây mô hình kiểm soát được rò rỉ thời gian mà vẫn mạnh, giữ thứ hạng trên một giai đoạn kiểm tra cuối, và dùng được trong quy trình thẩm định không?* Để trả lời, tôi dựng **pipeline `< T0` + chia theo thời gian + Lockbox một lần** (B). Kết quả: **V5 vượt mô hình cũ trên VALIDATION, thêm lịch sử bureau và đồ thị hợp đồng nâng tiếp, và thứ hạng giữ nguyên trên giai đoạn kiểm tra cuối (hiệu năng của pipeline hiện có, chưa phải PIT-clean)**. Từ đó: **ý nghĩa nghiệp vụ** (C) → **hệ thống hỗ trợ quyết định** (D) → **điều không thành công** (E) → **đóng góp và giới hạn** (F).

Thứ tự thật của dự án (V2 → V3 → V4 → V5 → E01…E10) **không** đưa lên slide chính; chỉ để ở backup B4.

## 3. Slide chính — tiêu đề chính là thông điệp (Rule 1)

Mỗi slide: **Tiêu đề** = câu duy nhất muốn hội đồng nhớ · **Hình** = một hình, một điểm cần nhìn · **Câu dẫn mắt** (Rule 4) · **Backup** khi bị hỏi.

| # | Ưu tiên | Tiêu đề (thông điệp) | Hình duy nhất | Câu dẫn mắt | Backup |
|---|---|---|---|---|---|
| 1 | bắt buộc | Mô hình rủi ro tín dụng giữ thứ hạng khi dữ liệu trôi — và đến tay thẩm định viên | Tên đề tài, SV, GVHD | — | — |
| 2 | bắt buộc | Mô hình tốt hôm nay có thể sai ngày mai | Đường tỷ lệ vỡ nợ theo tháng, 2019-01 → 2020-10 | "Nhìn đoạn cuối bên phải: sau 04/2020 tỷ lệ vỡ nợ giảm từ 4,37% xuống 2,20%." | B1 |
| 3 | bắt buộc | Hai cái bẫy làm AUC đẹp giả: rò rỉ tương lai và chia ngẫu nhiên | 2 cột: "chia ngẫu nhiên" vs "chia theo thời gian" | "Cột trái là cách thường làm; cột phải là cách đồ án làm." Kết slide bằng câu hỏi nghiên cứu. | B2 |
| 4 | bắt buộc | Một pipeline, bốn khối, một luật: chỉ dùng sự kiện trước ngày quyết định | Sơ đồ Bronze → Silver → Gold → Mô hình → API/UI | "Luật `< T0` nằm ở mũi tên Silver → Gold; đây là PIT cấu trúc, trừ 4 predictor `static_0` đã xác nhận chứa sự kiện sau T0." | B3 |
| 5 | bắt buộc | Tập kiểm tra cuối bị khóa; đánh giá Lockbox cho mô hình thời Gold được đăng ký trước và thực hiện một lần | Thanh thời gian 4 đoạn: TRAIN_FIT 828.906 · TRAIN_STOP 241.856 · VALIDATION 226.794 · TEST 229.103 | "Đoạn xám bên phải là Lockbox: theo hồ sơ đã đối chiếu, không mô hình thời Gold (từ V5) nào được ghi nhận đã truy cập TEST trước Pha 5; hồ sơ này không loại trừ được mọi truy cập. Các mô hình legacy đã được chấm trên TEST từ trước (Addendum `DEC-FINAL-TEST-001`)." | B2, B6 |
| 6 | bắt buộc | V5 vượt mô hình cũ trên cùng VALIDATION; cả hai có giới hạn PIT | 2 cột ROC-AUC VALIDATION: Champion A 0,7592 · V5 Clean 0,7758 | "Cột phải cao hơn 0,0167; DeLong p = 3,27×10⁻²⁴; Champion A được dừng sớm trên chính VALIDATION (so sánh không đối xứng)." | B5 |
| 7 | bắt buộc | Lịch sử bureau sâu và đồ thị hợp đồng nâng AUC từ 0,776 lên 0,823 | 3 cột VALIDATION: V5 0,7758 · P2/E09 0,8149 · E08 0,8227 | "Bước nhảy lớn nhất là từ cột 1 sang cột 2 — nhờ dữ liệu bureau depth-2. Giới hạn: P2/E08 dùng lịch sử bureau cấp tháng trích ở 1/2020 (giả thuyết H2, chưa review) và đặc trưng OOF theo fold ngẫu nhiên; chưa khắc phục R-P0-02; chưa biết độ nhìn lại của D2 trên VALIDATION." | B4, B7 |
| 8 | bắt buộc | Trên giai đoạn kiểm tra cuối, thứ hạng giữ nguyên | 2 cột TEST: V5 Clean 0,8056 · E08 0,8546 (+0,0490, p_Holm = 4,57×10⁻¹³¹) | "Giả thuyết đăng ký trước; manifest điểm số commit **trước** khi mở nhãn. Mức chênh +0,0490 là của pipeline hiện có (cả hai mô hình chứa predictor R-P0-02), chưa quy được cho thông tin hợp lệ. Giới hạn của E08: lịch sử bureau cấp tháng trích ở 1/2020 (H2, giả thuyết chưa review); đặc trưng OOF theo fold ngẫu nhiên (O13); độ nhìn lại của D2 trên VALIDATION chưa được đo (E11)." | B6 |
| 9 | nên có | Cùng mức nợ xấu, E08 tự động duyệt thêm 4,6 điểm % hồ sơ (mô phỏng `SIMULATION_ONLY`) | 2 cột tỷ lệ auto-approve: V5 85,45% · E08 90,07% (nợ xấu nhóm duyệt 1,15% vs 1,12%) | "Chiều cao khác nhau, nhưng nhãn nợ xấu trên đầu cột gần như bằng nhau." | B8 |
| 10 | bắt buộc | Thẩm định viên thấy lý do, mô phỏng được, và quyết định qua 4 mắt | Ảnh chụp 1 màn hình chi tiết hồ sơ (mã lý do 2 lớp + What-If DSR) | "Bên trái là lý do; bên phải là thanh trượt mô phỏng; nút dưới cùng gửi cho Checker." | B9, demo |
| 11 | bắt buộc | Bốn điều không như kỳ vọng — và chúng tôi ghi lại thay vì giấu (Rule 6) | Bảng 4 dòng: kỳ vọng · thực tế · học được (xem §4) | "Dòng 1 là phát hiện thú vị nhất." | B10 |
| 12 | bắt buộc | E08 vượt V5 trong kiểm định đăng ký trước nhưng chưa phải mô hình đang phục vụ | 2 cột: E08 (AUC cao, cần 5 fold GNN + GRU + P2) vs V5 + Platt (đang phục vụ, `promotion: NONE`) | "Đánh đổi là độ phức tạp phục vụ, không phải độ chính xác. Lựa chọn mô hình phục vụ thuộc TASK 05; mọi thay đổi cần DEC riêng." | B11 |
| 13 | bắt buộc | Đóng góp và giới hạn | 2 cột: 3 đóng góp · 4 giới hạn (từ §1, câu 6–7) | "Giới hạn quan trọng nhất là cột phải, dòng 1: chỉ một bộ dữ liệu." | — |
| 14 | bắt buộc | Take-home message (Rule 8) | 5 dòng, xem §5 | — | — |

**Lưu ý khi làm hình (Rule 2, K.I.S.S.):**
- Một bảng màu cho cả bài: V5 Clean luôn một màu, E08 luôn một màu, Champion A luôn xám. Tên mô hình giữ nguyên giữa các slide (không lúc "V5" lúc "Challenger").
- Không dán nguyên bảng Lockbox 6 mô hình × 11 cột lên slide chính; chỉ giữ 2–3 cột cần nói, phần còn lại vào backup.
- Cỡ chữ đọc được từ 3–5 m; tối đa ~20 chữ ngoài tiêu đề.
- Slide 6: phải nói rõ Champion A là mô hình cũ **không đạt PIT** (xem Q&A 2) — đừng để hội đồng tự phát hiện.

## 4. Slide 11 — điều không thành công (Rule 6: kỳ vọng · thực tế · đã kiểm tra · học được)

| Kỳ vọng | Thực tế | Bằng chứng | Học được |
|---|---|---|---|
| 5 biến thuế D08 thêm thông tin thu nhập | Độ phủ 47–67% (2019-01..08), gãy còn 2,5% (2019-09), 0% từ 2019-10 → biến đại diện thời gian | `reports/audits/p0_feature_temporal_coverage.md` (R-P0-01) | Phải kiểm tra độ phủ theo tháng trước khi tin vào một biến |
| V5 dừng nhờ early stopping | Chạm trần 400 cây, best iteration 393, patience 30 → cờ không chứng minh hội tụ | Erratum `DEC-CHALLENGER-004` | Không tin cờ log; đọc số vòng thực tế |
| Stacking gated LR (E10) tốt hơn ở mọi nhóm | Tụt ở nhóm không lịch sử: 0,7310 vs 0,7607 (163 ca vỡ nợ, chỉ thăm dò) | Lockbox report §1, `DEC-EXP-008` | Mô hình phức tạp có thể hy sinh khách hàng "hồ sơ mỏng" |
| PD hiệu chỉnh khớp tỷ lệ thật | Trên TEST, PD trung bình 3,07% vs vỡ nợ thật 2,20%; phiên bản "shift" còn kém hơn "frozen" | Caveat 1 `DEC-FINAL-TEST-001` | Xếp hạng giữ được, nhưng mức PD cần hiệu chỉnh lại khi tỷ lệ nền đổi |

## 5. Take-home message (Rule 8) — "nếu hội đồng chỉ nhớ 5 điều"

1. **Câu hỏi:** mô hình PD có thể kiểm soát rò rỉ thời gian (PIT cấu trúc), vừa mạnh, vừa giữ thứ hạng qua giai đoạn kiểm tra cuối không?
2. **Phát hiện:** có — E08 đạt 0,8546 vs 0,8056 trên 229.103 ca COVID, đánh giá đúng một lần, đăng ký trước. Đây là hiệu năng của pipeline hiện có (chứa predictor R-P0-02), chưa phải PIT-clean; mức chênh +0,0490 chưa quy được cho thông tin hợp lệ. Giới hạn của E08: lịch sử bureau cấp tháng trích ở 1/2020 (H2, giả thuyết chưa review); đặc trưng OOF theo fold ngẫu nhiên (O13); độ nhìn lại của D2 trên VALIDATION chưa được đo (E11).
3. **Ý nghĩa:** cùng mức nợ xấu, tự động duyệt thêm ~4,6 điểm % hồ sơ; thẩm định viên có lý do và kiểm soát 4 mắt.
4. **Giới hạn quan trọng nhất:** một bộ dữ liệu; mức PD lệch khi tỷ lệ vỡ nợ đổi.
5. **Bước tiếp (đề xuất, cần DEC và Human phê duyệt; `DEC-FINAL-TEST-001` cấm đổi champion):** TASK 04 (ngưỡng và chi phí, theo kịch bản), TASK 05 (lựa chọn mô hình khách quan), hiệu chỉnh PD theo tỷ lệ nền mới, kiểm chứng R-P0-02.

## 6. Backup slides (Rule 7) — đánh số để nhảy thẳng tới

| # | Nội dung | Nguồn |
|---|---|---|
| B1 | Tỷ lệ vỡ nợ theo tháng, 4 split | `CLAUDE.md` §3, Lockbox report |
| B2 | Bảng split đầy đủ + guardrail tĩnh G14 (cấm random split), G15 (cách ly TEST) | `CLAUDE.md` §3–4, `scripts/fast_check.py` |
| B3 | 17 bảng Silver, 134 biến Gold D01–D09, gate PIT cấu trúc `FUTURE_RISK = 0` (theo nhóm, không chứng minh không rò rỉ), kiểm toán PIT 243,4M dòng | `PROJECT_STATE.md` (Silver, Gold) |
| B4 | Thang thí nghiệm E01–E10 theo thời gian thật (đã bỏ khỏi slide chính) | `DECISIONS.md` DEC-EXP-001..009 |
| B5 | V5: Gini 0,5516, KS 0,4121, PSI vs Champion A 0,0391, Protocol A/B | `DEC-CHALLENGER-004` |
| B6 | Quy trình Lockbox: 5A chấm mù → commit manifest → 5B mở nhãn; dry-run parity `max_abs_diff = 3,25e-08` | `DEC-FINAL-TEST-001`, `reports/lockbox/` |
| B7 | E08: 6 kiểm định DeLong Holm, nhóm BOTH/ONLY_CBA, guardrail không lịch sử | `DEC-EXP-007` |
| B8 | Bảng LogLoss/Brier/ECE/SLA cut đầy đủ; top-10% capture 54,2% vs 45,6% | Lockbox report §1 |
| B9 | Kiến trúc API, RBAC, hồ sơ quyết định SHA-256, guardrail chính sách; load test 800/800 lỗi = 0 | `DEC-API-004`, `DEC-API-005`, `PROJECT_STATE.md` |
| B10 | Biểu đồ độ phủ biến thuế theo tháng | `reports/audits/p0_feature_temporal_coverage.md` |
| B11 | Yêu cầu phục vụ E08 và phương án kho đặc trưng offline | `DEC-EXP-007` hệ quả 3 |
| B12 | Q2 SR 11-7: ΔPR-AUC CI95 [−0,00485; −0,00053], 0/133.168 vi phạm đơn điệu | `DEC-FINAL-TEST-001` |
| B13 | CSI 134 biến TRAIN_FIT → VALIDATION: mean 0,1848, max 4,4460 | `models/challenger_v5/stability_report_train_vs_val.json` |

## 7. Câu hỏi khó dự kiến (Rule 5: nghe hết · dừng · trả lời trọng tâm · không bịa)

| Câu hỏi | Trả lời ngắn | Backup |
|---|---|---|
| E08 tốt hơn, sao không phục vụ E08? | Phục vụ E08 cần 5 fold GNN + GRU + bureau depth-2; đồ án giữ V5 + Platt để đảm bảo đồng nhất train–serve và khóa sổ sau Lockbox. Hướng đi (đề xuất, cần DEC mới) là kho đặc trưng tính trước. | B11 |
| So với Champion A có công bằng không? | Champion A là mô hình cũ không đạt PIT, 108 biến; so trên cùng 226.794 ca VALIDATION, Protocol B cân bằng cỡ mẫu. Kết luận chính của đồ án dựa trên Q1/Q2 (không dùng Champion A). Champion A được dừng sớm trên chính VALIDATION nên chênh lệch trên VALIDATION là so sánh không đối xứng. | B5 |
| Vì sao AUC trên TEST cao hơn VALIDATION? | AUC tăng đồng loạt ở mọi mô hình (V5 0,776 → 0,806; E08 0,823 → 0,855), nên so sánh hợp lệ là **chênh lệch giữa các mô hình trên cùng tập**, không phải giữa hai giai đoạn. Ngoài điều đó: "dữ liệu hiện tại chưa cho phép kết luận nguyên nhân." | B6 |
| Làm sao chắc không rò rỉ? | Không thể khẳng định chắc: luật `< T0` bảo đảm PIT cấu trúc (sự kiện xảy ra trước ngày quyết định), không bảo đảm giá trị đã được biết tại T0. Dự án đã phát hiện 4 predictor chứa sự kiện sau T0 (R-P0-02) và các bảng trích sau T0 (X0/X0.1, chưa review); `FUTURE_RISK = 0` là gate theo nhóm, không chứng minh sạch. Điều đã kiểm soát: guardrail tĩnh G15 chặn truy cập TEST, manifest commit trước khi mở nhãn. | B3, B6 |
| Sao không dùng random split / K-Fold? | Bài toán là ổn định theo thời gian; chia ngẫu nhiên trộn tương lai vào huấn luyện. Code bị chặn tĩnh bởi G14. | B2 |
| Q2 "không kém" nhưng CI PR-AUC nằm dưới 0? | Đúng, CI [−0,00485; −0,00053] nằm dưới 0 nhưng trên biên −0,005 đăng ký trước; biên an toàn chỉ 0,00015 — tôi nói rõ điều đó. | B12 |
| LGD 45% trong EL lấy từ đâu? | Giả định cố định trong UI (`EL = PD×EAD×LGD`). **Trước buổi bảo vệ: xác nhận và ghi nguồn** (thường dẫn mức 45% của Basel F-IRB cho khoản không bảo đảm). | — |
| Không biết câu trả lời? | "Tôi chưa có câu trả lời chắc chắn. Nếu kiểm tra, bước đầu tiên tôi sẽ làm là …" — **không bịa**. | — |

## 8. Tập luyện (Rule 3)

- Lượt 1: tự bấm giờ, ghi âm; đánh dấu slide nào giải thích quá 2 phút.
- Lượt 2: trước GVHD/senior, yêu cầu hỏi xoáy các câu §7.
- Lượt 3: trước người ngoài ngành; ghi lại thuật ngữ họ hỏi (PIT, AUC, Lockbox, PD) → thêm một câu giải nghĩa ở lần đầu xuất hiện.
- Nhớ thông điệp từng slide (cột "Tiêu đề" §3) và câu chuyển tiếp, không nhớ từng câu.

## 9. Checklist trước ngày bảo vệ (bài gốc + rủi ro riêng của dự án)

- [ ] Mỗi slide một thông điệp; tiêu đề là câu khẳng định (§3).
- [ ] Chữ/hình đọc được từ cuối phòng; màu và tên mô hình thống nhất.
- [ ] Bài nói vừa thời gian cho phép (đã bấm giờ ≥ 2 lượt).
- [ ] Đã tập trả lời §7; biết số thứ tự backup B1–B13.
- [ ] Có slide take-home (§5).
- [ ] File lưu ở laptop + USB + cloud (PDF + PPTX).
- [ ] **Demo Web UI:** có video quay sẵn và ảnh chụp dự phòng nếu máy chủ không khởi động; chạy demo trên audit DB riêng (`CODEMAP.md` §5); tài khoản demo `maker_01` / `checker_a` / `risk_manager`.
- [ ] **Đường dẫn có dấu "ĐA2":** từng gây lỗi Unicode (ghi nhận trong `DEC-FINAL-TEST-001`) — chạy thử demo trên đúng máy trình chiếu, hoặc sao sang thư mục không dấu.
- [ ] Phiên đăng nhập mất khi uvicorn khởi động lại — khởi động không `--reload` lúc demo.
- [ ] Đến sớm kiểm tra máy chiếu, màu, font, chuột, micro, mạng (demo chạy local, không cần mạng).
- [ ] Xác nhận nguồn LGD 45% (§7).
- [ ] Trang phục, giờ đến, kế hoạch buổi sáng.
