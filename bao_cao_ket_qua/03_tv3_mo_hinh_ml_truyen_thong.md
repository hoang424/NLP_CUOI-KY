# Báo cáo Kết quả Phần 3: Mô hình Machine Learning truyền thống trên đặc trưng TF-IDF — _TV3_

- **Phụ trách:** Thành viên 3 (`feat/ml-models`)
- **Phạm vi mảng việc:** Tiếp nhận bộ dữ liệu sạch [stories_clean.csv](../data/processed/stories_clean.csv) (`20.805` mẫu; `train = 14.603`, `val = 3.085`, `test = 3.117`) và bộ biến đổi **TF-IDF `(1, 2)`-gram `10.000` chiều** từ [tfidf_vectorizer.pkl](../models/tfidf_vectorizer.pkl) do TV2 bàn giao $\rightarrow$ Huấn luyện, hiệu chỉnh xác suất và tinh chỉnh 3 thuật toán ML truyền thống (`MultinomialNB`, `LinearSVC`, `LogisticRegression`) $\rightarrow$ Tối ưu ngưỡng quyết định theo từng nhãn, đánh giá trên tập Test độc lập, phân tích cặp nhãn nhầm lẫn và giải thích đặc trưng `coef_` bàn giao cho TV4.
- **Trạng thái:** **Hoàn thành đầy đủ trên `20.805` truyện (`35` nhãn chuẩn, `test = 3.117` mẫu).**

---

## 1. Thiết kế mô hình và quy trình thực nghiệm

### 1.1. Biểu diễn đặc trưng đầu vào dùng chung
Toàn bộ 3 thuật toán Machine Learning truyền thống sử dụng chung một ma trận **TF-IDF `(1, 2)`-gram `10.000` chiều** (`sublinear_tf=True`, chuẩn hóa `L2`) được nạp trực tiếp từ [tfidf_vectorizer.pkl](../models/tfidf_vectorizer.pkl) đã fit duy nhất trên tập `train` (`14.603` mẫu). Việc cố định cùng một không gian đặc trưng đầu vào giúp loại trừ sai lệch do biểu diễn văn bản, bảo đảm phép đối chiếu phản ánh trực tiếp năng lực phân tách của từng họ thuật toán dưới chiến lược **Binary Relevance (`OneVsRestClassifier`)** với `RANDOM_STATE = 42`.

Xét về bản chất mô hình xác suất, `MultinomialNB` được xây dựng trên giả định phân phối đa thức cho dữ liệu đếm, trong khi `TF-IDF` sau biến đổi log-sublinear và chuẩn hóa `L2` tạo ra các vector số thực trong đoạn `[0, 1]`. Vì vậy, xác suất hậu nghiệm đầu ra của `MultinomialNB` trên các thể loại ít mẫu thường phân bố ở vùng giá trị thấp (dưới `0.20`), đòi hỏi quy trình đánh giá phải tách biệt khâu xếp hạng xác suất khỏi khâu chọn ngưỡng quyết định.

### 1.2. Quy trình tinh chỉnh siêu tham số, hiệu chỉnh xác suất và tối ưu ngưỡng
Trên bài toán `35` nhãn có độ mất cân bằng cao (mật độ nhãn dương trung bình `0.0874`), đánh giá siêu tham số trực tiếp tại ngưỡng cứng `0.5` dễ bỏ sót các cấu hình giữ nguyên phân phối xác suất tự nhiên (`class_weight=None`). Quy trình huấn luyện tại [03_ml_baselines.ipynb](../notebooks/03_ml_baselines.ipynb) và [ml_models.py](../src/models/ml_models.py) được thiết kế theo 3 bước chuẩn hóa:

1. **Chọn siêu tham số độc lập ngưỡng theo `Macro PR-AUC`:** Toàn bộ lưới ứng viên của 3 họ mô hình được xếp hạng trên tập `val` (`3.085` mẫu) theo **`Macro PR-AUC` (`Macro Average Precision`)**; trong trường hợp điểm số ngang nhau mới xét tiếp `Macro-F1` sau tối ưu ngưỡng.
2. **Hiệu chỉnh xác suất Platt cho `LinearSVC`:** Đầu ra mặc định của `LinearSVC` là khoảng cách siêu phẳng (`decision_function`) chưa quy chuẩn trên cùng thang đo giữa `35` bộ phân loại nhị phân độc lập. Mô hình `Linear SVM` được bọc `CalibratedClassifierCV(cv=3)` để ánh xạ điểm lề sang xác suất hiệu chỉnh trong `[0, 1]`, bảo đảm tính nhất quán khi tính `Macro PR-AUC`, tìm ngưỡng và chọn nhãn dự phòng (`argmax`).
3. **Tối ưu ngưỡng quyết định thống nhất (`THRESHOLD_GRID`):** Sau khi xác định siêu tham số tối ưu cho từng họ thuật toán, hệ thống quét lưới `81` điểm từ `0.05` đến `0.85` (bước `0.01`) trên tập `val` cho từng nhãn để tối đa hóa `F1`. Khi nhiều mức ngưỡng đạt cùng giá trị `F1` cực đại, thuật toán chọn mức gần `0.5` nhất nhằm tránh lệch ngưỡng quá mức trên các nhãn ít mẫu (`tham_hiem`: `9`, `quan_truong`: `10`).

---

## 2. Kết quả khảo sát và tinh chỉnh trên tập Validation (`3.085` mẫu)

### 2.1. Đối chiếu Baseline mặc định tại ngưỡng 0.5 và Macro PR-AUC
Ở cấu hình mặc định chưa hiệu chỉnh ngưỡng (`0.5`), cả 3 mô hình đều dự đoán dè dặt (`1.37–1.46` nhãn/truyện so với trung bình thực tế `3.19` trên `val`), dẫn đến `Macro-F1` thấp dù khả năng xếp hạng gốc (`Macro PR-AUC`) thể hiện rõ sự phân tầng giữa các thuật toán:

| Experiment ID | Mô hình (mặc định) | `train Macro-F1` (`0.5`) | `val Macro-F1` (`0.5`) | `val Micro-F1` (`0.5`) | `val Samples-F1` (`0.5`) | `val Macro PR-AUC` | `val Hamming` (`0.5`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `TN0_naive_baseline` | Naive Prior Baseline | — | 0.0203 | 0.2636 | 0.2505 | 0.0912 | 0.0882 |
| `TN1_multinomial_nb` | Multinomial NB (`alpha=1.0`) | 0.1615 | 0.1187 | 0.4293 | 0.4188 | 0.2647 | 0.0752 |
| `TN2_linear_svm` | Linear SVM (`C=1.0, Platt cv=3`) | 0.5543 | 0.2082 | 0.4547 | 0.4577 | 0.3696 | 0.0711 |
| `TN3_logistic_regression` | Logistic Regression (`C=1.0`) | 0.2459 | 0.1751 | 0.4712 | 0.4663 | **0.3737** | **0.0703** |

### 2.2. Hiệu quả hiệu chỉnh xác suất và tối ưu ngưỡng trên tập Validation
- **Đối chứng hiệu chỉnh xác suất Platt trên `LinearSVC` (`val`):** So với biến thể không hiệu chỉnh (`Macro PR-AUC = 0.3760`, `Macro-F1 = 0.4241`, `Micro-F1 = 0.5389`, `Samples-F1 = 0.5191`), `LinearSVC` bọc `CalibratedClassifierCV(cv=3)` tại `C=0.1, cw=None` đạt **`Macro PR-AUC = 0.3878`**, **`Macro-F1 = 0.4385`**, **`Micro-F1 = 0.5652`** và **`Samples-F1 = 0.5500`**.
- **Tổng hợp kết quả sau chọn siêu tham số và tối ưu ngưỡng `0.05–0.85`** (bộ ngưỡng 35 nhãn lưu tại [ml_thresholds.json](../models/ml_thresholds.json)):

| Experiment ID | Mô hình | Siêu tham số tối ưu (theo `val Macro PR-AUC`) | `val Macro PR-AUC` | `val Macro-F1` (`0.5` $\rightarrow$ `tuned`) | `val Micro-F1` (`0.5` $\rightarrow$ `tuned`) | `val Samples-F1` (`0.5` $\rightarrow$ `tuned`) | Số nhãn TB (`0.5` $\rightarrow$ `tuned`) |
|---|---|---|---:|---:|---:|---:|---:|
| `TN1_multinomial_nb` | Multinomial NB (TF-IDF) | `alpha=0.1` | 0.3240 | 0.2013 $\rightarrow$ **0.3694** | 0.4711 $\rightarrow$ **0.5228** | 0.4592 $\rightarrow$ **0.5017** | 1.76 $\rightarrow$ 4.92 |
| `TN2_linear_svm` | **Linear SVM (TF-IDF)** | `C=0.1, cal=Platt(cv=3), cw=None` | **0.3878** | 0.2810 $\rightarrow$ **0.4385** | 0.4954 $\rightarrow$ **0.5652** | 0.4950 $\rightarrow$ **0.5500** | 1.59 $\rightarrow$ 4.43 |
| `TN3_logistic_regression` | Logistic Regression (TF-IDF) | `C=5.0, cw=None` | 0.3777 | 0.2482 $\rightarrow$ **0.4235** | 0.5019 $\rightarrow$ **0.5467** | 0.4890 $\rightarrow$ **0.5273** | 1.78 $\rightarrow$ 4.52 |

---

## 3. Kết quả đánh giá trên tập Test (`3.117` mẫu — `35` nhãn)

### 3.1. Bảng đối chiếu các mô hình ML truyền thống ([experiments.csv](../outputs/tables/experiments.csv))

| Experiment ID | Mô hình | Đặc trưng | `Macro-F1` | `Micro-F1` | `Samples-F1` | `Macro PR-AUC` | Subset Accuracy | `Hamming Loss` | Batch Test / E2E 1 mẫu |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `TN0_naive_baseline` | Naive Prior Baseline | Label Prior | 0.0202 | 0.2631 | 0.2481 | 0.0902 | 0.0000 | **0.0875** | — |
| `TN1_multinomial_nb` | Multinomial NB (TF-IDF) | TF-IDF (`1–2` gram) | 0.3659 | 0.5163 | 0.4942 | 0.3402 | 0.0167 | 0.1117 | 142.48 ms / 75.71 ms |
| `TN2_linear_svm` | **Linear SVM (TF-IDF)** | TF-IDF (`1–2` gram) | **0.4132** | **0.5503** | **0.5288** | **0.3963** | **0.0231** | 0.0973 | 247.58 ms / 122.76 ms |
| `TN3_logistic_regression` | Logistic Regression (TF-IDF) | TF-IDF (`1–2` gram) | 0.4034 | 0.5348 | 0.5130 | 0.3806 | **0.0231** | 0.1016 | **32.15 ms** / **45.46 ms** |

> **Nhận xét về thang đo đánh giá:** Do `91.26%` ô nhãn trong ma trận đích mang giá trị `0`, `Naive Prior Baseline` đạt `Hamming Loss = 0.0875` (thấp nhất toàn bảng) đơn thuần nhờ chỉ gán `1.00` nhãn phổ biến nhất cho mỗi truyện, trong khi `Macro-F1` chỉ đạt `0.0202`. Tương tự, `Subset Accuracy` đòi hỏi khớp đồng thời cả `35` nhãn cùng lúc nên dao động quanh `1.67%–2.31%`. Do đó, **`Macro-F1`**, **`Micro-F1`**, **`Samples-F1`** và **`Macro PR-AUC`** đóng vai trò bộ thước đo trọng tâm đánh giá chất lượng phân loại đa nhãn.

### 3.2. Hiệu năng chi tiết 35 thể loại của mô hình ML tốt nhất (`Linear SVM TF-IDF`)

| STT | Thể loại | Precision | Recall | F1-score | Support (`test`) |
|---|---|---:|---:|---:|---:|
| 1 | `co_dai` (Cổ đại) | 0.8249 | 0.8449 | **0.8348** | 909 |
| 2 | `dam_my` (Đam mỹ) | 0.8655 | 0.7642 | **0.8117** | 598 |
| 3 | `ngon_tinh` (Ngôn tình Nam–Nữ) | 0.6804 | 0.9431 | **0.7905** | 1.704 |
| 4 | `hien_dai` (Hiện đại / Đô thị) | 0.5804 | 0.8600 | **0.6931** | 936 |
| 5 | `tien_hiep` (Tiên hiệp) | 0.5290 | 0.7311 | **0.6139** | 212 |
| 6 | `bach_hop` (Bách hợp) | 0.7000 | 0.5147 | **0.5932** | 68 |
| 7 | `mat_the` (Mạt thế) | 0.5000 | 0.6038 | **0.5470** | 53 |
| 8 | `xuyen_khong` (Xuyên không / Xuyên nhanh) | 0.4780 | 0.6126 | **0.5370** | 444 |
| 9 | `trinh_tham` (Trinh thám) | 0.5065 | 0.5652 | **0.5342** | 69 |
| 10 | `trong_sinh` (Trọng sinh) | 0.5668 | 0.4754 | **0.5171** | 366 |
| 11 | `nu_cuong` (Nữ cường) | 0.3913 | 0.7076 | **0.5040** | 537 |
| 12 | `vong_du` (Võng du / Game) | 0.4394 | 0.5472 | **0.4874** | 53 |
| 13 | `sung` (Sủng / Ngọt) | 0.4437 | 0.4910 | **0.4661** | 778 |
| 14 | `huyen_huyen` (Huyền huyễn) | 0.3801 | 0.5357 | **0.4447** | 364 |
| 15 | `cung_dau` (Cung đấu) | 0.3324 | 0.6122 | **0.4309** | 196 |
| 16 | `linh_di` (Linh dị / Kinh dị) | 0.4731 | 0.3860 | **0.4251** | 114 |
| 17 | `dien_van` (Điền văn) | 0.4254 | 0.4185 | **0.4219** | 184 |
| 18 | `khac` (Khác) | 0.2829 | 0.4875 | **0.3580** | 441 |
| 19 | `kiem_hiep` (Kiếm hiệp) | 0.4222 | 0.3065 | **0.3551** | 62 |
| 20 | `khoa_huyen` (Khoa huyễn) | 0.2652 | 0.4795 | **0.3415** | 73 |
| 21 | `nguoc` (Ngược) | 0.2668 | 0.4725 | **0.3410** | 345 |
| 22 | `hoc_duong` (Học đường / Truyện teen) | 0.2281 | 0.5306 | **0.3190** | 49 |
| 23 | `he_thong` (Hệ thống) | 0.3221 | 0.2963 | **0.3087** | 162 |
| 24 | `quan_su` (Quân sự) | 0.2727 | 0.3243 | **0.2963** | 37 |
| 25 | `di_gioi` (Dị giới) | 0.2879 | 0.2969 | **0.2923** | 64 |
| 26 | `tong_tai` (Tổng tài) | 0.2000 | 0.4898 | **0.2840** | 98 |
| 27 | `hai_huoc` (Hài hước) | 0.1896 | 0.4816 | **0.2721** | 326 |
| 28 | `lich_su` (Lịch sử / Dã sử) | 0.2500 | 0.2500 | **0.2500** | 56 |
| 29 | `tham_hiem` (Thám hiểm) | 0.1667 | 0.4444 | **0.2424** | 9 |
| 30 | `nu_phu` (Nữ phụ) | 0.1642 | 0.3667 | **0.2268** | 30 |
| 31 | `doan_van` (Đoản văn) | 0.1417 | 0.5273 | **0.2234** | 165 |
| 32 | `di_nang` (Dị năng) | 0.1800 | 0.2872 | **0.2213** | 94 |
| 33 | `gia_dau` (Gia đấu) | 0.2124 | 0.2124 | **0.2124** | 113 |
| 34 | `quan_truong` (Quan trường) | 0.1818 | 0.1818 | **0.1818** | 11 |
| 35 | `tieu_thuyet` (Tiểu thuyết) | 0.0820 | 0.0862 | **0.0840** | 116 |

### 3.3. Phân tích cặp nhãn nhầm lẫn và giải thích đặc trưng TF-IDF
- **Ma trận cặp nhãn nhầm `35×35` ([error_confusion_pairs.png](../outputs/figures/error_confusion_pairs.png)) và các mẫu lỗi tiêu biểu ([error_cases_sample.csv](../outputs/tables/error_cases_sample.csv)):** Trên mô hình tốt nhất `Linear SVM (TF-IDF)`, các cặp `False Positive` lớn nhất gồm `ngon_tinh -> nu_cuong` (`475`), `ngon_tinh -> hai_huoc` (`366`), `co_dai -> nu_cuong` (`364`), `ngon_tinh -> nguoc` (`337`), `ngon_tinh -> doan_van` (`319`) do các thẻ sắc thái nhân vật và giọng văn thường đồng xuất hiện trong cùng một tác phẩm. Hệ thống lọc được `1.133` truyện thuộc 4 nhóm lỗi trọng tâm và xuất 12 mẫu đại diện (trường `summary_snippet` lưu nguyên văn `summary` gốc trước tiền xử lý để đối chiếu trực quan).
- **Giải thích trọng số tuyến tính `coef_` (`Logistic Regression` — [top_features_per_genre.png](../outputs/figures/top_features_per_genre.png)):** Do `LinearSVC` được bọc trong `CalibratedClassifierCV(cv=3)` không có một vector trọng số `coef_` đơn nhất, `Logistic Regression` được dùng để trích trực tiếp trọng số đặc trưng. Các từ khóa có trọng số dương lớn nhất phản ánh đúng từ vựng chuyên biệt từng thể loại, đồng thời làm lộ một số nhiễu crawl/chưa dừng còn sót như tên tài khoản `ngocquynh520` (`ngon_tinh`) hoặc các từ phổ thông `cái`, `làm` (`lich_su`):
  - `tien_hiep` (*tu_tiên 10.21, tu_chân 7.96, tông_môn 6.30*) phân biệt rõ với `kiem_hiep` (*giang_hồ 10.38, võ_lâm 6.67, võ_hiệp 5.07*).
  - `mat_the` (*zombie 8.27, tận thế 7.81, tang_thi 5.83*) phân biệt với `khoa_huyen` (*thế_giới 6.17, vũ_trụ 5.75, viễn_tưởng 5.22*) và `di_nang` (*không_gian 5.05, năng_lực 4.98, biến_dị 3.46*).
  - `trinh_tham` (*cảnh_sát 8.48, phá_án 6.53, thi_thể 4.79*), `vong_du` (*game 11.61, trò_chơi 9.53, online 5.03*), `linh_di` (*quỷ 10.18, thần_quái 6.46*), `cung_dau` (*cung_đình 6.28, hoàng_đế 4.88*), `tham_hiem` (*phiêu_lưu 6.72, vùng_đất 3.85*), `quan_truong` (*cán_bộ 3.11, quan 3.00, triều_đình 2.87*).
- **Biểu đồ đánh giá đã xuất (`outputs/figures/`):** [ml_model_comparison.png](../outputs/figures/ml_model_comparison.png), [ml_f1_per_label.png](../outputs/figures/ml_f1_per_label.png), [ml_confusion_matrices.png](../outputs/figures/ml_confusion_matrices.png), [error_confusion_pairs.png](../outputs/figures/error_confusion_pairs.png), [top_features_per_genre.png](../outputs/figures/top_features_per_genre.png).

---

## 4. Tổng kết mảng việc và kiểm thử

- **`Linear SVM (TF-IDF, C=0.1, Platt cv=3)`** đạt kết quả dẫn đầu nhóm ML trên toàn bộ các chỉ số trọng tâm (**`Macro-F1 = 0.4132`**, **`Micro-F1 = 0.5503`**, **`Samples-F1 = 0.5288`**, **`Macro PR-AUC = 0.3963`**), cao hơn `20` lần so với mốc tham chiếu `Naive Prior Baseline` (`Macro-F1 = 0.0202`).
- **`Logistic Regression (TF-IDF, C=5.0)`** đạt **`Macro-F1 = 0.4034`**, **`Micro-F1 = 0.5348`**, **`Macro PR-AUC = 0.3806`** với thời gian suy luận nhanh nhất (`32.15 ms` toàn tập Test; `45.46 ms` đầu–cuối cho một văn án).
- **`Multinomial NB (TF-IDF, alpha=0.1)`** đạt **`Macro-F1 = 0.3659`**, **`Micro-F1 = 0.5163`**, **`Macro PR-AUC = 0.3402`**, hoàn thiện bộ 3 mô hình baseline ML bàn giao cho TV4 cùng 3 tệp mô hình `.pkl`, [ml_thresholds.json](../models/ml_thresholds.json) và [experiments.csv](../outputs/tables/experiments.csv).
- **Unit tests ([tests/test_metrics.py](../tests/test_metrics.py)):** **4/4 PASS**.
