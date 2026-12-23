# Đồ án NLP Cuối kỳ (Đề 11): Phân loại thể loại văn học / truyện tiếng Việt

Dự án xây dựng pipeline xử lý ngôn ngữ tự nhiên (NLP) hoàn chỉnh để phân loại **đa nhãn (multi-label)** thể loại cho phần giới thiệu/tóm tắt truyện tiếng Việt trên bộ **35 nhãn chuẩn (`20.815` truyện)** thu thập từ 4 nguồn (`wetruyen.com`, `truyenfull.live`, `metruyenchu.com.vn`, `webnovel.vn`), phục vụ môn học Xử lý Ngôn ngữ Tự nhiên.

## Tổng quan Pipeline (7 giai đoạn)

1. **Giai đoạn 1 – Thu thập đa nguồn, Khử trùng & Chuẩn hóa 35 nhãn (`src/crawl/` — TV1):**
   - Thu thập toàn bộ 42 chuyên mục thể loại trên **`wetruyen.com`** (`18.739` bản ghi URL duy nhất $\rightarrow$ `18.617` truyện duy nhất nội bộ) làm nền tảng, đồng thời bổ sung 10 thể loại thiếu mẫu từ **`truyenfull.live`** (`2.121` bản ghi URL duy nhất), **`metruyenchu.com.vn`** (`420` truyện có văn án thật, gồm `145` `Dã Sử`) và **`webnovel.vn`** (`247` bản ghi). Tổng hợp **`21.527` bản ghi thô**.
   - Khử trùng tên truyện và văn án liên nguồn (`21.527` $\rightarrow$ `20.926` truyện duy nhất), chuẩn hóa **42 thẻ gốc $\rightarrow$ 35 nhãn chuẩn (`GENRE_LABELS`)**: hợp nhất 3 cặp đồng trục ngữ nghĩa (`Đô Thị + Hiện Đại -> hien_dai`, `Xuyên Không + Xuyên Nhanh -> xuyen_khong`, `Lịch Sử + Dã Sử -> lich_su`), chuẩn hóa `Truyện Teen -> hoc_duong`, duy trì 32 nhãn riêng biệt theo định nghĩa thể loại (`di_nang`, `mat_the`, `khoa_huyen`, `di_gioi`, `tham_hiem`, `cung_dau`, `gia_dau`, `tong_tai`, `nu_phu`, `quan_su`, `quan_truong`, `doan_van`, `tieu_thuyet`, `khac`...) và loại bỏ 4 thẻ nguồn gốc quốc gia/địa lý (`Việt Nam`, `Light Novel`, `Đông Phương`, `Phương Tây`) cùng sách phi hư cấu. Xuất **`20.815` truyện hợp lệ** ra `data/processed/stories.csv`.
2. **Giai đoạn 2 – Khám phá dữ liệu (EDA) & Kiểm tra dữ liệu gốc (`notebooks/01_eda.ipynb` — TV1):**
   - Thống kê phân bố 35 lớp (từ `71` đến `9.649` mẫu), `label cardinality = 3.0595`, `label density = 0.0874`, ma trận đồng xuất hiện `35×35`, biểu đồ `outputs/figures/eda_overview.png` và kiểm tra `%` chất lượng văn bản gốc (`summary`) theo 4 nguồn.
3. **Giai đoạn 3 – Tiền xử lý tiếng Việt & Chống rò rỉ nhãn (`src/preprocessing/` — TV2):**
   - Tiếp nhận `stories.csv` từ TV1, chuẩn hóa Unicode (`NFC`) $\rightarrow$ xóa footer bản quyền (`COPYRIGHT_FOOTER_RE`), xóa chữ Hán CJK (`CJK_RE`), chuẩn hóa chuỗi thoát `rn` $\rightarrow$ tách từ dính ranh giới hoa/thường & `số -> hoa` (`split_case_boundaries`) $\rightarrow$ xóa HTML/URL/ký tự đặc biệt $\rightarrow$ lowercase $\rightarrow$ loại bỏ header/metadata & rò rỉ nhãn (`HEADER_GENRE_BLOCK_RE`, `METADATA_VALUE_RE`, `LEAKAGE_KEYWORDS`) $\rightarrow$ tách từ tiếng Việt (`underthesea`) & lọc `125` stopwords (`data/stopwords/vietnamese_stopwords.txt`, giữ `12` đại từ nhân xưng và lọc `17` token metadata).
   - Lọc bỏ `10` mẫu `< MIN_CLEAN_TOKENS = 5` còn **`20.805` mẫu** và kiểm tra chất lượng đầu vào `tokens` theo 4 nguồn.
4. **Giai đoạn 4 – Chia tập phân tầng & Trích xuất TF-IDF dùng chung (`src/pipeline.py`, `src/features/` — TV2):**
   - Chia tập phân tầng đa nhãn **Train / Val / Test** (`14.603` / `3.085` / `3.117`, `IterativeStratification`, `RANDOM_STATE = 42`) **trước** khi fit vectorizer, lưu ra `data/processed/stories_clean.csv`.
   - Trích xuất **TF-IDF (`10.000` chiều, 1–2 gram, `sublinear_tf=True`)** fit duy nhất trên tập Train (`models/tfidf_vectorizer.pkl`), làm không gian đặc trưng dùng chung cho cả 3 mô hình ML truyền thống và mô hình Deep Learning `MLP (TF-IDF)`.
5. **Giai đoạn 5 – Huấn luyện mô hình & Tối ưu ngưỡng (`src/models/`, `notebooks/03`–`04` — TV3, TV4):**
   - So sánh công bằng **4 mô hình (`TN1`–`TN4`, gồm 3 ML truyền thống và 1 Deep Learning)** trên cùng vector TF-IDF (`10.000` chiều) (chọn siêu tham số & checkpoint theo `Macro PR-AUC`, tối ưu ngưỡng thống nhất `0.05–0.85` trên tập `val`):
     1. `TN1_multinomial_nb`: **Multinomial Naive Bayes** + One-vs-Rest trên TF-IDF (`alpha=0.1`)
     2. `TN2_linear_svm`: **Linear SVM** (`LinearSVC` kèm hiệu chỉnh xác suất Platt `CalibratedClassifierCV(cv=3)`) + One-vs-Rest trên TF-IDF (`C=0.1`, `cw=None`)
     3. `TN3_logistic_regression`: **Logistic Regression** + One-vs-Rest trên TF-IDF (`C=5.0`, `cw=None`)
     4. `TN4_mlp`: **MLP (`TFIDFMLPClassifier`)** — Mạng nơ-ron đa tầng trên TF-IDF (`hidden_dims=(512, 256)`, `Input Dropout=0.3`, `Linear -> BatchNorm1d -> GELU -> Dropout(0.5)`, `BCEWithLogitsLoss` với `sqrt pos_weight`)
6. **Giai đoạn 6 – Đánh giá mô hình, Kiểm định & Phân tích lỗi (`src/evaluation/`, `notebooks/03`–`04` — TV3, TV4):**
   - Đánh giá một lần trên tập kiểm tra độc lập (`3.117` mẫu); phân tích cặp nhãn nhầm lẫn `35×35`, mẫu lỗi và top đặc trưng `coef_` trong `notebooks/03_ml_baselines.ipynb`; kiểm định độ tin cậy Bootstrap 95% CI, phân tích theo phân khúc dữ liệu và độ nhạy ngưỡng cho cả 4 mô hình trong `notebooks/04_deep_learning.ipynb`.
7. **Giai đoạn 7 – Ứng dụng Demo (`app/streamlit_app.py`, `src/crawl/url_fetcher.py` — TV4):**
   - Giao diện Streamlit gồm 2 tab (`Phân loại truyện` và `Phân tích & Đánh giá`): hỗ trợ nhập đoạn giới thiệu hoặc dán URL truyện để tự trích văn án, chọn một trong **4 mô hình** (`Linear SVM`, `Logistic Regression`, `MLP`, `Multinomial Naive Bayes`), hiển thị các thể loại đạt ngưỡng kèm Top-5 từ khóa đóng góp, đối chiếu thẻ gốc (nếu lấy từ URL) và xem các biểu đồ đánh giá/EDA theo lựa chọn.

## Kết quả thực nghiệm trên tập Test (`3.117` mẫu, `35` nhãn)

| Experiment ID | Mô hình | Biểu diễn đặc trưng | `Macro-F1` | `Micro-F1` | `Samples-F1` | `Macro PR-AUC` | Subset Accuracy | `Hamming Loss` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `TN1_multinomial_nb` | Multinomial NB (TF-IDF) | TF-IDF (1–2 gram) | 0.3659 | 0.5163 | 0.4942 | 0.3402 | 0.0167 | 0.1117 |
| `TN2_linear_svm` | **Linear SVM (TF-IDF)** | TF-IDF (1–2 gram) | **0.4132** | **0.5503** | **0.5288** | **0.3963** | 0.0231 | **0.0973** |
| `TN3_logistic_regression` | Logistic Regression (TF-IDF) | TF-IDF (1–2 gram) | 0.4034 | 0.5348 | 0.5130 | 0.3806 | 0.0231 | 0.1016 |
| `TN4_mlp` | MLP (TF-IDF) | TF-IDF (1–2 gram) | 0.3815 | 0.5308 | 0.5163 | 0.3573 | **0.0327** | 0.1025 |

## Cấu trúc thư mục

```text
NLP_CUỐI KỲ/
├── README.md                     # Hướng dẫn cài đặt, chạy pipeline, chạy ứng dụng
├── KE_HOACH.md                   # Kế hoạch kỹ thuật chi tiết
├── PHAN_CONG.md                  # Phân công công việc & hợp đồng dữ liệu giữa các thành viên
├── requirements.txt              # Danh sách thư viện Python dùng chung
├── .gitignore                    # Chặn file tạm, dữ liệu crawl thô, môi trường ảo (giữ sẵn models/*.pkl & mlp.pt để chạy ngay)
├── data/
│   ├── README.md                 # Tài liệu dữ liệu, bảng định nghĩa 42 thẻ -> 35 nhãn & cào đa nguồn
│   ├── raw/                      # Dữ liệu crawl thô (webtruyen, truyenfull, metruyenchu, webnovel)
│   ├── labeled/                  # Dữ liệu định dạng Label Studio (lưu trữ)
│   ├── processed/                # stories.csv (20.815 mẫu), stories_clean.csv (20.805 mẫu, 35 nhãn)
│   └── stopwords/                # vietnamese_stopwords.txt (125 từ dừng)
├── src/
│   ├── config.py                 # Đường dẫn, RANDOM_STATE=42, 35 GENRE_LABELS, tham số chung
│   ├── crawl/                    # crawler.py, sources.py, merge_data.py, url_fetcher.py
│   ├── preprocessing/            # clean.py, tokenizer.py, leakage.py
│   ├── features/                 # bow_tfidf.py
│   ├── models/                   # ml_models.py, mlp.py
│   ├── evaluation/               # metrics.py
│   └── pipeline.py               # Chạy toàn bộ pipeline đầu cuối (TN1 -> TN4)
├── notebooks/                    # 01_eda.ipynb -> 04_deep_learning.ipynb (đủ 4 notebook cho TV1 -> TV4)
├── bao_cao_ket_qua/              # Nhật ký kết quả từng thành viên (TV1 -> TV4)
├── models/                       # tfidf_vectorizer.pkl, *.pkl, mlp.pt, *_thresholds.json
├── outputs/
│   ├── figures/                  # 6 biểu đồ EDA, so sánh mô hình, DL learning curves, F1 theo nhãn, phân tích lỗi
│   └── tables/                   # experiments.csv, error_analysis_by_slice.csv, error_cases_sample.csv
├── app/
│   └── streamlit_app.py          # Ứng dụng demo Streamlit (ML + MLP)
├── reports/                      # bao_cao.pdf, slides.pdf, demo_backup.mp4
└── tests/                        # 34 unit tests (crawler_and_merge, preprocessing, metrics, models)
```

## Hướng dẫn cài đặt & sử dụng

### 1. Tạo môi trường ảo & cài đặt thư viện

> **Khuyến nghị Python 3.10+.** Nếu máy dùng đúng Python `3.9.7`, tệp `requirements.txt` có điều kiện loại trừ `streamlit` (`python_full_version != "3.9.7"`), hãy cài bổ sung `pip install streamlit` riêng hoặc ưu tiên nâng lên Python 3.10+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Chạy ngay ứng dụng Demo Streamlit (không cần huấn luyện lại)

Toàn bộ mô hình đã huấn luyện sẵn (`models/*.pkl`, `models/mlp.pt`, `models/*_thresholds.json`) đã được đóng gói sẵn trong repository. Sau khi `git clone` / `git pull` và cài thư viện ở Bước 1, bạn có thể chạy thẳng giao diện dự đoán ngay:

```powershell
# Cách 1: Chạy trực tiếp qua Python (tự chọn .venv)
.\.venv\Scripts\python.exe app/streamlit_app.py

# Cách 2: Chạy qua CLI của Streamlit
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py
```

> Chạy các lệnh từ thư mục gốc của repository (nơi có `requirements.txt`). Khi Streamlit khởi động, mở địa chỉ `Local URL` hiển thị trong terminal để sử dụng demo. Nhấn `Ctrl+C` trong terminal để dừng ứng dụng.

### 3. Huấn luyện lại toàn bộ pipeline (Tùy chọn)

Chỉ cần chạy bước này nếu bạn thay đổi dữ liệu hoặc muốn huấn luyện lại toàn bộ thí nghiệm (`TN1`–`TN4`):

```powershell
.\.venv\Scripts\python.exe -m src.pipeline
```

Kết quả mô hình (`.pkl`, `mlp.pt`, `ml_thresholds.json`, `dl_thresholds.json`) được lưu trong `models/` và bảng đối chiếu các thí nghiệm được ghi vào `outputs/tables/experiments.csv`.

### 4. Chạy kiểm thử đơn vị (34 Unit Tests)

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

## Phân công thành viên

Chi tiết phạm vi công việc và tệp phụ trách của từng thành viên xem tại [PHAN_CONG.md](PHAN_CONG.md):

- **TV1 - Nguyễn Thùy Dương (`31241024100`):** Thu thập dữ liệu 4 nguồn, khử trùng, chuẩn hóa 35 nhãn & EDA (`src/crawl/sources.py`, `src/crawl/crawler.py`, `src/crawl/merge_data.py`, `notebooks/01_eda.ipynb`, `data/processed/stories.csv`).
- **TV2 - Văn Mỹ Tâm (`31241024570`):** Tiền xử lý tiếng Việt, chống rò rỉ nhãn, chia tập phân tầng & TF-IDF dùng chung (`src/preprocessing/`, `src/features/bow_tfidf.py`, `notebooks/02_preprocessing.ipynb`, `data/processed/stories_clean.csv`, `models/tfidf_vectorizer.pkl`).
- **TV3 - Điểu Xuân Hoàng (`31231024606`):** 3 mô hình ML truyền thống, độ đo đánh giá & phân tích lỗi ML (`src/models/ml_models.py`, `src/evaluation/metrics.py`, `notebooks/03_ml_baselines.ipynb`, `outputs/tables/experiments.csv`).
- **TV4 - Mạch Hồng Hải (`31241025432`):** Mô hình `MLP (TF-IDF)`, đối chiếu ML–DL, pipeline tổng & ứng dụng web Văn Lục (`src/models/mlp.py`, `src/pipeline.py`, `src/crawl/url_fetcher.py`, `app/streamlit_app.py`, `notebooks/04_deep_learning.ipynb`, `models/mlp.pt`).
- Toàn bộ tham số dùng chung (`RANDOM_STATE = 42`, `GENRE_LABELS`, `TFIDF_PARAMS`) được cố định tại `src/config.py`.
