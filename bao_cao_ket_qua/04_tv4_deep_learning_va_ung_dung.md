# Báo cáo Kết quả Phần 4: Deep Learning MLP (TF-IDF), Đối chiếu hệ thống và Ứng dụng Demo — _TV4_

- **Phụ trách:** Thành viên 4 (`feat/dl-app`)
- **Phạm vi mảng việc:** Tiếp nhận bộ dữ liệu sạch [stories_clean.csv](../data/processed/stories_clean.csv) (`20.805` mẫu; `train = 14.603`, `val = 3.085`, `test = 3.117`), ma trận đặc trưng chung **`TF-IDF (1, 2)-gram 10.000 chiều`** ([tfidf_vectorizer.pkl](../models/tfidf_vectorizer.pkl)) từ TV2 và 3 mô hình ML truyền thống từ TV3 $\rightarrow$ Thiết kế, tinh chỉnh và huấn luyện **`MLP (TF-IDF)` (`TN4_mlp`)** $\rightarrow$ Kiểm định thống kê Bootstrap 95% CI, phân tích lỗi đa chiều trên cả 4 mô hình (`TN1`–`TN4`) $\rightarrow$ Hoàn thiện pipeline đầu cuối ([pipeline.py](../src/pipeline.py)) và ứng dụng Streamlit ([streamlit_app.py](../app/streamlit_app.py)).
- **Trạng thái:** **Hoàn thành đầy đủ trên `20.805` truyện (`35` nhãn chuẩn, `test = 3.117` mẫu).**

---

## 1. Thiết kế đầu vào dùng chung và kiến trúc `TFIDFMLPClassifier`

Toàn bộ hệ thống phân loại — gồm 3 mô hình Machine Learning truyền thống ở TV3 và mô hình Deep Learning ở TV4 — vận hành trên **cùng một không gian đặc trưng `TF-IDF (1, 2)-gram` (`10.000` chiều, `sublinear_tf=True`)** do TV2 tạo từ tập `train` (`14.603` mẫu). Cách thiết kế này loại bỏ hoàn toàn sai khác do phương pháp biểu diễn văn bản, cho phép đánh giá công bằng năng lực mô hình hóa phi tuyến của mạng nơ-ron đa tầng (Multi-Layer Perceptron) so với các bộ phân loại tuyến tính và xác suất trên cùng ma trận đặc trưng thưa.

- **Cài đặt kiến trúc ([mlp.py](../src/models/mlp.py)):** Lớp `TFIDFMLPClassifier` nhận đầu vào `10.000` chiều và đi qua chuỗi biến đổi chuẩn hóa:
  - `Input Dropout` (`in_drop`) trực tiếp trên vector TF-IDF nhằm chống học vẹt từ khóa cục bộ.
  - Hai tầng ẩn kết nối đầy đủ `Linear -> BatchNorm1d -> GELU -> Dropout` với kích thước `(512, 256)` (hoặc cấu hình gọn `(256, 128)` trong tập thử nghiệm).
  - Tầng đầu ra tuyến tính sinh `35` logit độc lập tương ứng `35` thể loại.
- **Chiến lược huấn luyện xử lý mất cân bằng nhãn:** Áp dụng hàm mất mát `BCEWithLogitsLoss` kết hợp trọng số dương làm mượt căn bậc hai (`pos_weight = clip(sqrt(N_neg / N_pos), max=3.5)`) qua `compute_pos_weights()`, bộ tối ưu AdamW cùng bộ lập lịch `OneCycleLR` (tối đa `15 epochs`, `batch_size = 256`) và Early Stopping (`patience = 5`) giám sát `val Macro PR-AUC`.
- **Nạp dữ liệu thưa hiệu quả:** Hàm `make_sparse_dataloader()` giữ ma trận CSR dưới dạng thưa cho đến khi cắt từng mini-batch, chuyển sang tensor dày ngay trong vòng lặp huấn luyện để tiết kiệm RAM và đạt tốc độ thực thi ổn định trên CPU.

---

## 2. Tinh chỉnh cấu hình và tối ưu ngưỡng `MLP (TF-IDF)` ([04_deep_learning.ipynb](../notebooks/04_deep_learning.ipynb))

Quá trình khảo sát 4 tổ hợp kiến trúc, điều chuẩn và trọng số mất cân bằng trên tập `val` (`3.085` mẫu), sắp xếp theo tiêu chí độc lập ngưỡng **`val Macro PR-AUC`**:

| Cấu hình thử nghiệm | Epoch chạy | Thời gian (s) | `val Macro PR-AUC` | `val Macro-F1 (0.5)` | `val Macro-F1 (tuned)` | `val Micro-F1` | `val Samples-F1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`MLP(512, 256), drop=0.5, in_drop=0.3, lr=1e-3, wd=1e-2, pw=sqrt(3.5)`** | **15** | **148.15** | **0.3540** | **0.3509** | **0.4122** | 0.5319 | 0.5157 |
| `MLP(512, 256), drop=0.4, in_drop=0.2, lr=2e-3, wd=1e-3, pw=sqrt(3.5)` | 10 | 99.55 | 0.3495 | 0.3506 | 0.3984 | 0.5329 | 0.5170 |
| `MLP(256, 128), drop=0.4, in_drop=0.2, lr=2e-3, wd=1e-3, pw=sqrt(3.5)` | 15 | 115.34 | 0.3451 | 0.3369 | 0.3972 | **0.5391** | **0.5243** |
| `MLP(512, 256), drop=0.4, in_drop=0.2, lr=2e-3, wd=1e-3, pw=None` | 15 | 149.48 | 0.3411 | 0.2811 | 0.3956 | 0.5325 | 0.5185 |

- **Cơ chế điều chuẩn quyết định hiệu năng:** Tăng đồng thời `input_dropout = 0.3`, `dropout = 0.5` và `weight_decay = 1e-2` kết hợp `pos_weight = sqrt(3.5)` giúp mô hình `MLP(512, 256)` tránh hiện tượng quá khớp sớm trên `10.000` chiều TF-IDF thưa, đạt đỉnh **`val Macro PR-AUC = 0.3540`** ở epoch 15 (`val_loss` đạt đáy `0.3460` tại epoch 4 trước khi hội tụ ổn định). Ngược lại, bỏ `pos_weight` (`pw=None`) làm `val Macro-F1` ở ngưỡng mặc định `0.5` tụt mạnh xuống `0.2811`.
- **Tối ưu ngưỡng phân loại:** Sau khi chọn checkpoint theo `val Macro PR-AUC`, bộ ngưỡng 35 nhãn được tối ưu trên đúng lưới **`THRESHOLD_GRID` (`0.05..0.85`, 81 điểm)** dùng chung với TV3 (`tune_per_label_thresholds`). Trên tập `val`, tối ưu ngưỡng đưa `Macro-F1` từ `0.3509` lên **`0.4122`**, `Micro-F1` từ `0.5319` lên **`0.5460`**, `Samples-F1` từ `0.5157` lên **`0.5310`** (số nhãn dự đoán trung bình điều chỉnh từ `2.90` lên `4.50`; `Hamming Loss` từ `0.0815` lên `0.0998`). Trọng số và bộ ngưỡng được lưu tại [mlp.pt](../models/mlp.pt) và [dl_thresholds.json](../models/dl_thresholds.json).

---

## 3. Đối chiếu toàn hệ thống trên tập Test (`3.117` mẫu — `35` nhãn)

| Experiment ID | Mô hình | Biểu diễn đặc trưng | `Macro-F1` | `Micro-F1` | `Samples-F1` | `Macro PR-AUC` | Subset Accuracy | `Hamming Loss` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `TN0_naive_baseline` | Naive Prior Baseline | Label Prior | 0.0202 | 0.2631 | 0.2481 | 0.0902 | 0.0000 | **0.0875** |
| `TN1_multinomial_nb` | Multinomial NB (TF-IDF) | TF-IDF (1–2 gram) | 0.3659 | 0.5163 | 0.4942 | 0.3402 | 0.0167 | 0.1117 |
| `TN2_linear_svm` | **Linear SVM (TF-IDF)** | TF-IDF (1–2 gram) | **0.4132** | **0.5503** | **0.5288** | **0.3963** | 0.0231 | 0.0973 |
| `TN3_logistic_regression` | Logistic Regression (TF-IDF) | TF-IDF (1–2 gram) | 0.4034 | 0.5348 | 0.5130 | 0.3806 | 0.0231 | 0.1016 |
| `TN4_mlp` | MLP (TF-IDF) | TF-IDF (1–2 gram) | 0.3815 | 0.5308 | 0.5163 | 0.3573 | **0.0327** | 0.1025 |

- Trên tập Test (`3.117` mẫu), **`TN4_mlp`** đạt **`Macro-F1 = 0.3815`**, **`Micro-F1 = 0.5308`**, **`Samples-F1 = 0.5163`**, **`Macro PR-AUC = 0.3573`** (`batch_infer = 610.77 ms`, `e2e_single = 67.71 ms`). Mô hình Deep Learning vượt `Multinomial NB (TF-IDF)` trên cả 4 độ đo chính, vượt `Logistic Regression` ở `Samples-F1` (`0.5163` so với `0.5130`) và đạt **`Subset Accuracy = 0.0327`** — mức khớp chính xác trọn bộ nhãn cao nhất toàn hệ thống nhờ khả năng học tương tác đồng xuất hiện giữa các thể loại tại tầng ẩn.
- Các thể loại đạt F1 cao nhất trên `MLP (TF-IDF)` gồm `co_dai` (`0.8342`), `ngon_tinh` (`0.8045`), `dam_my` (`0.7818`), `hien_dai` (`0.6461`), `tien_hiep` (`0.5634`), `xuyen_khong` (`0.4975`), `sung` (`0.4936`), `nu_cuong` (`0.4922`), `trong_sinh` (`0.4685`), `trinh_tham` (`0.4593`) và `vong_du` (`0.4528`).
- Trong bài toán `35` nhãn trên không gian `10.000` chiều TF-IDF thưa với `14.603` văn án huấn luyện, hai mô hình tuyến tính lề/xác suất (`Linear SVM = 0.4132`, `Logistic Regression = 0.4034`) giữ lợi thế ở các thể loại ít mẫu nhờ ánh xạ trực tiếp trọng số đặc trưng đơn lẻ, trong khi `MLP (512, 256)` thể hiện tốt nhất ở khả năng dự đoán đúng tổ hợp nhãn đồng thời trên từng truyện.
- Biểu đồ đã xuất: [dl_learning_curves.png](../outputs/figures/dl_learning_curves.png), [all_models_comparison.png](../outputs/figures/all_models_comparison.png), [dl_f1_per_label.png](../outputs/figures/dl_f1_per_label.png).

---

## 4. Kiểm định độ tin cậy thống kê và phân tích lỗi đa chiều

### 4.1. Kiểm định Bootstrap 95% CI (`1.000` lần trên `3.117` mẫu Test)

| Mô hình | `Macro-F1` (95% CI) | `Micro-F1` (95% CI) | `Samples-F1` (95% CI) | `Macro PR-AUC` |
|---|---|---|---|---:|
| **Linear SVM (TF-IDF)** | **0.4132** `[0.3976, 0.4279]` | **0.5503** `[0.5425, 0.5578]` | **0.5288** `[0.5200, 0.5371]` | **0.3963** |
| **Logistic Regression (TF-IDF)** | 0.4034 `[0.3850, 0.4190]` | 0.5348 `[0.5267, 0.5423]` | 0.5130 `[0.5042, 0.5213]` | 0.3806 |
| **MLP (TF-IDF)** | 0.3815 `[0.3655, 0.3947]` | 0.5308 `[0.5226, 0.5392]` | 0.5163 `[0.5078, 0.5249]` | 0.3573 |
| **Multinomial NB (TF-IDF)** | 0.3659 `[0.3503, 0.3789]` | 0.5163 `[0.5088, 0.5241]` | 0.4942 `[0.4861, 0.5023]` | 0.3402 |

- Kiểm định hiệu số `Macro-F1` theo cặp với khoảng tin cậy 95%: `Linear SVM - MLP` đạt **`[+0.0196, +0.0447]`**, `Logistic Regression - MLP` đạt **`[+0.0069, +0.0365]`** và `MLP - Multinomial NB` đạt **`[+0.0034, +0.0287]`** (cả ba đều dương hoàn toàn), khẳng định thứ hạng phân tách có ý nghĩa thống kê rõ ràng trên `TF-IDF`: `Linear SVM ~ Logistic Regression > MLP > Multinomial NB` (trong đó `Linear SVM - Logistic Regression` có 95% CI `[-0.0020, +0.0227]`).

### 4.2. Phân tích hiệu năng theo phân khúc dữ liệu ([error_analysis_by_slice.csv](../outputs/tables/error_analysis_by_slice.csv), [error_analysis_slices.png](../outputs/figures/error_analysis_slices.png))
- **Theo độ dài văn án:** Nhóm `>250 từ` (`n=808`, `avg_words=433.9`) đạt điểm số cao nhất ở cả 4 mô hình (`Linear SVM Micro-F1 = 0.5991 / Macro-F1 = 0.4519`, `LogReg = 0.5889 / 0.4264`, `MLP = 0.5845 / 0.4242`, `MNB = 0.5546 / 0.3891`), cao hơn rõ rệt so với nhóm văn án ngắn `<100 từ` (`n=666`, `avg_words=71.0`, `SVM Micro-F1 = 0.4921`, `MLP Micro-F1 = 0.4642`).
- **Theo cấu trúc văn án gốc:** Dù tiền xử lý đã loại sạch khối header `"Thể loại:"`, nhóm từng có header (`n=807`) vẫn đạt `Micro-F1` cao hơn nhóm không có header (`n=2.310`) trên cả 4 mô hình (`SVM = 0.5749` so với `0.5417`, `LogReg = 0.5678` so với `0.5235`, `MLP = 0.5414` so với `0.5271`) do nhóm này có độ dài cốt truyện trung bình lớn hơn (`avg_words = 282.6` so với `189.7` từ).
- **Theo số nhãn thực tế và nguồn thu thập:** Nhóm truyện `>=4 nhãn` (`n=1.141`, `avg_labels=4.87`) đạt `Micro-F1` cao nhất toàn cục (`SVM = 0.6133`, `LogReg = 0.6018`, `MLP = 0.6002`, `MNB = 0.5982`). Ở nhóm nguồn bổ sung (`truyenfull.live n=70`, `metruyenchu.com.vn n=5`, `webnovel.vn n=4`), điểm số thấp hơn `webtruyen.vn` (`n=3.038`) do các mẫu này tập trung vào các thể loại hiếm và văn phong đặc thù theo nguồn.

### 4.3. Phân loại lỗi thừa thiếu nhãn và độ nhạy ngưỡng `MLP (TF-IDF)`
- Với số nhãn trung bình thực tế trên Test là **`3.16`**, cả 4 mô hình có số nhãn dự đoán trung bình tương đương nhau (`Linear SVM = 4.41`, `Logistic Regression = 4.49`, `MLP = 4.49`, `Multinomial NB = 4.93`). Ở `MLP (TF-IDF)`, tỷ lệ khớp chính xác trọn bộ nhãn (`Exact Match`) đạt **`102 (3.3%)`** (cao hơn mức `72 (2.3%)` của `Linear SVM` và `Logistic Regression`), lỗi chỉ thừa nhãn (`FP_only`) là **`984 (31.6%)`**, lỗi chỉ thiếu nhãn (`FN_only`) là **`243 (7.8%)`**, vừa thừa vừa thiếu (`Both`) là **`1.493 (47.9%)`** và không trùng nhãn nào (`Zero_overlap`) là **`295 (9.5%)`**.
- Khảo sát độ nhạy ngưỡng trên nhãn `trong_sinh` của `MLP (TF-IDF)`: ngưỡng **`0.40`** đạt đỉnh đồng thời trên cả `val` (`0.4701`) lẫn `test` (`0.4747`, `Precision = 0.4334`, `Recall = 0.5246`), cho thấy ngưỡng tối ưu tổng quát hóa ổn định giữa hai tập dữ liệu.

---

## 5. Pipeline đầu cuối, Ứng dụng Demo Streamlit và Kiểm thử

- **Pipeline tổng hợp ([src/pipeline.py](../src/pipeline.py)):** Kết nối toàn bộ quy trình từ đọc dữ liệu sạch của TV2, vector hóa `TF-IDF (10.000)` dùng chung, huấn luyện 3 mô hình ML truyền thống cùng `MLP (TF-IDF)`, tối ưu ngưỡng thống nhất và xuất toàn bộ trọng số, ngưỡng và biểu đồ vào `models/` và `outputs/`.
- **Ứng dụng web Streamlit ([app/streamlit_app.py](../app/streamlit_app.py)), cấu hình giao diện ([.streamlit/config.toml](../.streamlit/config.toml)) và trích xuất URL ([src/crawl/url_fetcher.py](../src/crawl/url_fetcher.py)):**
  - Giao diện hai tab chính tách biệt (`Phân loại truyện` và `Phân tích & Đánh giá`), thiết kế gọn theo phong cách sản phẩm đọc truyện tiếng Việt.
  - **Tab `Phân loại truyện`:** Hỗ trợ **hai cách nhập liệu** gồm nhập/dán trực tiếp đoạn giới thiệu (hoặc chọn mẫu gợi ý, mặc định `"Tự nhập văn bản mới"`) và **dán đường dẫn truyện (URL)** qua `fetch_story_from_url()` (tái sử dụng các bộ tách HTML của [crawler.py](../src/crawl/crawler.py) kèm fallback `JSON-LD` / `og:description`, kiểm tra an toàn URL qua `validate_story_url()` và xử lý lỗi mạng/chặn bot thân thiện). Cho phép chọn 1 trong **4 mô hình** (`Linear SVM`, `Logistic Regression`, `MLP`, `Multinomial Naive Bayes`), tùy chỉnh ngưỡng tối ưu 35 lớp hoặc ngưỡng cố định; hiển thị thẻ từng thể loại đạt ngưỡng kèm **Top-5 từ khóa TF-IDF đóng góp dương nhiều nhất** (`explain_story_keywords()`: trung bình `coef_` ở `Linear SVM`, `coef_` ở `Logistic Regression`, log-odds ở `Multinomial Naive Bayes`, Input × Gradient qua `torch.autograd.grad` ở `MLP`), biểu đồ xác suất tương tác (`Top 10` / `Đủ 35`) có vạch ngưỡng áp dụng và mục **đối chiếu thẻ thể loại gốc trên trang web** khi lấy văn án từ URL.
  - **Tab `Phân tích & Đánh giá`:** Tóm tắt KPI tổng quan và 3 chế độ xem theo lựa chọn (`Hiệu năng mô hình`, `Phân tích lỗi & Từ khóa`, `Dữ liệu & Thể loại`) nạp động từ [experiments.csv](../outputs/tables/experiments.csv), [stories.csv](../data/processed/stories.csv), các bảng CSV và biểu đồ trong `outputs/figures/`.
- **Kiểm thử ([tests/test_models.py](../tests/test_models.py)):** **5/5 PASS** (tổng toàn dự án **34/34 PASS**, bao gồm thêm 3 unit test offline cho `url_fetcher.py` trong [tests/test_crawler_and_merge.py](../tests/test_crawler_and_merge.py) và kiểm thử giao diện tương tác `streamlit.testing.v1.AppTest` trên các luồng nhập tay, dán URL và chuyển đổi mô hình).

## 6. Việc còn lại trước khi thuyết trình
1. Chạy `.\.venv\Scripts\streamlit.exe run app/streamlit_app.py` trên máy để kiểm tra trực tiếp và quay video dự phòng lưu vào [reports/demo_backup.mp4](../reports/demo_backup.mp4).
2. Xuất [reports/bao_cao.pdf](../reports/bao_cao.pdf) và [reports/slides.pdf](../reports/slides.pdf) từ bộ báo cáo kết quả trong `bao_cao_ket_qua/`.
