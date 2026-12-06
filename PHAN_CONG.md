# Phân công công việc nhóm (Đề 11: Phân loại thể loại văn học / truyện tiếng Việt)

Tài liệu này quy định phạm vi công việc, hợp đồng dữ liệu đầu vào/đầu ra và quy trình bàn giao để **4 thành viên** phát triển song song mà không phụ thuộc chéo hoặc chồng chéo phạm vi.

## Bảng tổng quan phân công

| Thành viên | Mảng phụ trách chính | Nhánh Git | Thư mục / File sở hữu chính | Báo cáo kết quả |
|---|---|---|---|---|
| **TV1** | Thu thập đa nguồn, Khử trùng liên nguồn, Chuẩn hóa 35 nhãn, EDA & Kiểm tra dữ liệu gốc | `feat/crawl-eda` | `src/crawl/*`, `data/raw/*`, `data/processed/stories.csv`, `notebooks/01_eda.ipynb`, `outputs/figures/eda_overview.png`, `tests/test_crawler_and_merge.py` | `bao_cao_ket_qua/01_tv1_thu_thap_va_eda.md` |
| **TV2** | Tiền xử lý tiếng Việt, Chống rò rỉ nhãn, Chia tập, Kiểm tra đầu vào `tokens` & Trích xuất đặc trưng | `feat/preprocess-features` | `src/preprocessing/*`, `src/features/*`, `data/stopwords/*`, `data/processed/stories_clean.csv`, `notebooks/02_preprocessing.ipynb`, `tests/test_preprocessing.py` | `bao_cao_ket_qua/02_tv2_tien_xu_ly_va_dac_trung.md` |
| **TV3** | Mô hình ML truyền thống, Giải thích & Phân tích lỗi ML | `feat/ml-models` | `src/models/ml_models.py`, `notebooks/03_ml_baselines.ipynb`, `src/evaluation/metrics.py`, `tests/test_metrics.py` | `bao_cao_ket_qua/03_tv3_mo_hinh_ml_truyen_thong.md` |
| **TV4** | Mô hình Deep Learning (`MLP (TF-IDF)`), Đối chiếu ML–DL, Pipeline tổng & Ứng dụng Demo | `feat/dl-app` | `src/models/mlp.py`, `src/pipeline.py`, `notebooks/04_deep_learning.ipynb`, `app/streamlit_app.py`, `tests/test_models.py` | `bao_cao_ket_qua/04_tv4_deep_learning_va_ung_dung.md` |

> **Lưu ý chung:** Mọi thành viên tổng hợp kết quả thực nghiệm vào `bao_cao_ket_qua/` (xem [bao_cao_ket_qua/README.md](bao_cao_ket_qua/README.md)) trước khi ghép thành báo cáo PDF ([reports/bao_cao.pdf](reports/bao_cao.pdf)) và slide thuyết trình ([reports/slides.pdf](reports/slides.pdf)).

---

## 1. Thu thập đa nguồn, Chuẩn hóa 35 nhãn & EDA — _TV1_

| Công việc | Đầu ra (file) |
|---|---|
| Cào 42 chuyên mục `webtruyen.vn` (`18.739` bản ghi URL duy nhất) và 3 nguồn bổ sung 10 nhãn thiếu (`truyenfull.live`: `2.121`, `metruyenchu.com.vn`: `420`, `webnovel.vn`: `247`) | `src/crawl/sources.py`, `src/crawl/crawler.py`, `data/raw/*.csv` |
| Lập bảng định nghĩa 42 thẻ, khử trùng liên nguồn (`21.527 -> 20.926`), chuẩn hóa 42 $\rightarrow$ **35 nhãn** (`20.815` mẫu) | `src/crawl/merge_data.py`, `data/processed/stories.csv` |
| Thực hiện EDA đa nhãn (`cardinality=3.0595`, ma trận `35×35`, độ dài `summary`) & Kiểm tra chất lượng dữ liệu gốc `%` theo 4 nguồn | `notebooks/01_eda.ipynb`, `outputs/figures/eda_overview.png` |
| Kiểm thử đơn vị phần crawl 4 nguồn, tách HTML/URL an toàn, gộp URL duy nhất, khử trùng & chuẩn hóa 35 nhãn | `tests/test_crawler_and_merge.py` (`12` tests) |
| Viết báo cáo kết quả Phần 1 (bảng 42 thẻ gốc, cơ sở chuẩn hóa 35 nhãn, EDA & audit dữ liệu gốc bàn giao cho TV2) | `bao_cao_ket_qua/01_tv1_thu_thap_va_eda.md` |

**Chi tiết thực hiện & Giới hạn phạm vi:**
- TV1 xử lý trọn vẹn chặng **`data/raw/*` $\rightarrow$ `data/processed/stories.csv`** (`49` cột), giữ nguyên văn bản gốc `summary` để TV2 tiền xử lý; TV1 **không** chạm vào `stories_clean.csv`, `tokens` hay chia tập `train/val/test`.
- Chuẩn hóa 42 thẻ gốc $\rightarrow$ **35 nhãn chuẩn** qua `GENRE_MAPPING`: hợp nhất 3 cặp đồng trục (`Đô Thị + Hiện Đại`, `Xuyên Không + Xuyên Nhanh`, `Lịch Sử + Dã Sử`), loại 4 thẻ nguồn gốc địa lý/quốc gia (`Việt Nam`, `Light Novel`, `Đông Phương`, `Phương Tây`) và duy trì 32 nhãn riêng biệt còn lại.

**Bàn giao:**

| Đầu ra của TV1 | Ai dùng |
|---|---|
| `data/processed/stories.csv` + Bảng kiểm tra chất lượng gốc (`summary`) | TV2 đọc làm đầu vào duy nhất để tiền xử lý, chia tập & xuất `stories_clean.csv`; TV4 hiển thị thống kê EDA đa nguồn trên Streamlit |
| `outputs/figures/eda_overview.png` | TV4 nhúng vào tab EDA của `app/streamlit_app.py` và cả nhóm đưa vào báo cáo/slide |

---

## 2. Tiền xử lý tiếng Việt, Kiểm tra đầu vào & Trích xuất đặc trưng — _TV2_

| Công việc | Đầu ra (file) |
|---|---|
| Làm sạch Unicode `NFC`, xóa CJK/footer/`rn`, tách từ dính (`split_case_boundaries`) & chống rò rỉ nhãn (`HEADER_GENRE_BLOCK_RE`, `METADATA_VALUE_RE`, `LEAKAGE_KEYWORDS`) | `src/preprocessing/clean.py`, `src/preprocessing/leakage.py` |
| Tách từ tiếng Việt (`underthesea`), lọc `125` từ dừng (giữ `12` đại từ, lọc `17` từ metadata) & lọc `MIN_CLEAN_TOKENS = 5` | `src/preprocessing/tokenizer.py`, `data/stopwords/vietnamese_stopwords.txt` |
| Chia tập phân tầng đa nhãn (`20.805` mẫu: `train=14.603`, `val=3.085`, `test=3.117`, `RANDOM_STATE=42`) & xuất `stories_clean.csv` | `data/processed/stories_clean.csv`, `notebooks/02_preprocessing.ipynb` |
| Kiểm tra chất lượng đầu vào `tokens` sau tiền xử lý theo 4 nguồn (`%`) & đối chiếu 10 mẫu trước/sau xử lý | `notebooks/02_preprocessing.ipynb`, `bao_cao_ket_qua/02_tv2_tien_xu_ly_va_dac_trung.md` |
| Xây dựng bộ vector hóa TF-IDF dùng chung (`10.000` chiều, `(1, 2)`-gram, `sublinear_tf=True`) | `src/features/bow_tfidf.py`, `models/tfidf_vectorizer.pkl` |
| Viết unit test kiểm tra làm sạch, tách dính hoa/thường & `số -> hoa`, CJK/footer/`rn`, chống rò rỉ nhãn & stopwords | `tests/test_preprocessing.py` (`13` tests) |
| Viết báo cáo kết quả Phần 2 | `bao_cao_ket_qua/02_tv2_tien_xu_ly_va_dac_trung.md` |

**Chi tiết thực hiện & Giới hạn phạm vi:**
- TV2 nhận đầu vào duy nhất từ `data/processed/stories.csv` của TV1 và chịu trách nhiệm trọn vẹn chặng **`stories.csv` $\rightarrow$ `stories_clean.csv` (`52` cột) + module trích xuất đặc trưng**; TV2 **không** phụ trách crawl hay khử trùng nguồn raw.
- Bộ vector hóa `TfidfVectorizer` chỉ được phép `fit` trên tập `train` (`14.603` mẫu).

**Bàn giao:**

| Đầu ra của TV2 | Ai dùng |
|---|---|
| `data/processed/stories_clean.csv` + `models/tfidf_vectorizer.pkl` (`src/features/bow_tfidf.py`) | TV3 dùng cho 3 mô hình ML truyền thống (`MNB`, `Linear SVM`, `LogReg`) và TV4 dùng chung cho `MLP (TF-IDF)` |

---

## 3. Mô hình Machine Learning truyền thống, Giải thích & Phân tích lỗi ML — _TV3_

| Công việc | Đầu ra (file) |
|---|---|
| Xây dựng 3 thuật toán ML đa nhãn dùng chung `TF-IDF` (`Multinomial NB`, `Linear SVM` hiệu chỉnh Platt, `Logistic Regression`) | `src/models/ml_models.py` |
| Tinh chỉnh siêu tham số theo `Macro PR-AUC` & tối ưu ngưỡng thống nhất `0.05–0.85` trên tập `val` (`TN0`–`TN3`) | `notebooks/03_ml_baselines.ipynb`, `models/ml_thresholds.json` |
| Phân tích ma trận cặp nhãn `35×35`, trích xuất 12 mẫu lỗi & giải thích từ khóa `coef_` của `Logistic Regression` | `outputs/figures/error_confusion_pairs.png`, `outputs/tables/error_cases_sample.csv`, `outputs/figures/top_features_per_genre.png` |
| Chuẩn hóa module tính độ đo đa nhãn (`Macro/Micro/Samples-F1`, `Macro PR-AUC`) & lưu bảng thí nghiệm | `src/evaluation/metrics.py`, `outputs/tables/experiments.csv` |
| Viết unit test kiểm tra hàm đánh giá và ghi bảng thí nghiệm | `tests/test_metrics.py` (`4` tests) |
| Viết báo cáo kết quả Phần 3 | `bao_cao_ket_qua/03_tv3_mo_hinh_ml_truyen_thong.md` |

---

## 4. Deep Learning (`MLP (TF-IDF)`), Đối chiếu ML–DL, Pipeline tổng & Ứng dụng Demo — _TV4_

| Công việc | Đầu ra (file) |
|---|---|
| Cài đặt **`MLP (TF-IDF)` (`TFIDFMLPClassifier`)** (`Linear -> BatchNorm1d -> GELU -> Dropout`) | `src/models/mlp.py`, `notebooks/04_deep_learning.ipynb` |
| Huấn luyện `TN4_mlp` trên TF-IDF dùng chung (`10.000` chiều), chọn checkpoint theo `Macro PR-AUC`, lưu trọng số & ngưỡng | `models/mlp.pt`, `models/dl_thresholds.json` |
| Ghép pipeline chạy đầu cuối từ dữ liệu $\rightarrow$ feature $\rightarrow$ `TN0`–`TN4` $\rightarrow$ biểu đồ & CSV | `src/pipeline.py` |
| Kiểm định Bootstrap 95% CI (4 mô hình), phân tích lát cắt dữ liệu, tỷ lệ lỗi thừa/thiếu & độ nhạy ngưỡng `MLP (TF-IDF)` | `notebooks/04_deep_learning.ipynb`, `outputs/tables/error_analysis_by_slice.csv`, `outputs/figures/error_analysis_slices.png` |
| Viết unit test kiểm tra forward, nạp batch thưa, tối ưu ngưỡng và checkpoint `MLP` + ML | `tests/test_models.py` (`5` tests) |
| Xây dựng ứng dụng demo Streamlit (nhập văn bản + dán URL, giải thích từ khóa) + quay video dự phòng | `app/streamlit_app.py`, `src/crawl/url_fetcher.py`, `.streamlit/config.toml`, `reports/demo_backup.mp4` |
| Viết báo cáo kết quả Phần 4 | `bao_cao_ket_qua/04_tv4_deep_learning_va_ung_dung.md` |

---

## Quy ước phối hợp & Kiểm thử tích hợp

1. Mọi hằng số (`RANDOM_STATE = 42`, đường dẫn, `GENRE_LABELS`, `TFIDF_PARAMS`) lấy từ `src/config.py`.
2. Trước khi tạo Pull Request vào `main`, mỗi thành viên tự chạy `.\.venv\Scripts\python.exe -m pytest tests/ -v` (**34 tests**).
3. Trước buổi bảo vệ, kiểm tra toàn bộ pipeline và giao diện `.\.venv\Scripts\streamlit.exe run app/streamlit_app.py`.
