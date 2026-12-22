# Kế hoạch đồ án NLP: Phân loại thể loại truyện tiếng Việt

## Yêu cầu đề bài (đề số 11: Văn học × Text classification)

- Nhóm tối đa 3–4 thành viên; đăng ký nhóm và đề qua **LMS** (mỗi đề tối đa 2 nhóm).
- Dữ liệu **tiếng Việt**, thuộc lĩnh vực **văn học**; tự crawl hoặc dùng dataset có sẵn.
- Có đủ quy trình 7 bước: **thu thập đa nguồn và chuẩn hóa 35 nhãn → khám phá dữ liệu (EDA) → tiền xử lý chống rò rỉ nhãn → chia tập phân tầng và trích xuất TF-IDF dùng chung → huấn luyện mô hình và tối ưu ngưỡng → đánh giá mô hình và phân tích lỗi → ứng dụng demo**.
- Dùng ít nhất **3 mô hình ML truyền thống** (`Multinomial Naive Bayes`, `Linear SVM`, `Logistic Regression`) và **1 mô hình Deep Learning** (`MLP (TF-IDF)`).
- Có **ứng dụng** (`app/streamlit_app.py`) chạy trực quan để nhập tóm tắt và dự đoán đa nhãn.
- Nộp: code trên **GitHub** (có mô tả + phân công từng thành viên), **báo cáo PDF** theo mẫu LMS (tỷ lệ trùng lặp < 25%), **slide**.
- Hạn nộp: **2 ngày trước lịch thi**. Chấm: Chương trình 40%, Báo cáo 40%, Thuyết trình + QA 20%.

---

## Định nghĩa bài toán

- **Loại bài toán:** phân loại **đa nhãn (multi-label)**. Một truyện có thể thuộc nhiều thể loại cùng lúc.
- **Input:** phần giới thiệu/tóm tắt của một truyện tiếng Việt (`summary`).
- **Output:** tập các thể loại chuẩn của truyện, ví dụ `{tien_hiep, huyen_huyen, xuyen_khong}`; biểu diễn bằng vector nhị phân độ dài **35** (`GENRE_LABELS`).
- **Nhãn:** xây dựng từ 42 thẻ thể loại trên `wetruyen.com` kết hợp mở rộng 10 nhãn thiếu mẫu từ `truyenfull.live`, `metruyenchu.com.vn`, `webnovel.vn`, khử trùng và chuẩn hóa thành **35 nhãn chuẩn** (`20.815` truyện hợp lệ, mỗi nhãn có ít nhất `71` mẫu `quan_truong`).
- **Lưu ý rò rỉ nhãn:** cắt cụm metadata `"Thể loại: ... Văn án:"` ở đầu văn bản và xóa các từ khóa chuyên biệt trong `LEAKAGE_KEYWORDS` ở bước tiền xử lý.

---

## Cấu trúc thư mục

```text
NLP_CUỐI KỲ/
├── README.md                     # Hướng dẫn cài đặt, chạy pipeline, chạy ứng dụng
├── KE_HOACH.md                   # File này
├── PHAN_CONG.md                  # Phân công công việc từng thành viên
├── requirements.txt              # Thư viện dùng chung
├── .gitignore                    # __pycache__, data thô, môi trường ảo (giữ sẵn models/*.pkl & mlp.pt)
│
├── data/
│   ├── README.md                 # Tài liệu bộ dữ liệu, định nghĩa 42 thẻ & bảng chuẩn hóa 35 nhãn
│   ├── raw/                      # Dữ liệu crawl thô (webtruyen, truyenfull, metruyenchu, webnovel)
│   ├── labeled/                  # Dữ liệu định dạng Label Studio (lưu trữ)
│   ├── processed/
│   │   ├── stories.csv           # 20.815 truyện đã gộp, khử trùng & chuẩn hóa 35 nhãn (49 cột)
│   │   └── stories_clean.csv     # 20.805 mẫu (>= 5 token) + summary_clean, tokens, split (52 cột)
│   └── stopwords/
│       └── vietnamese_stopwords.txt
│
├── src/
│   ├── config.py                 # Đường dẫn, RANDOM_STATE=42, 35 GENRE_LABELS, tham số chung
│   ├── crawl/                    # crawler.py (4 nguồn), sources.py (42 -> 35), merge_data.py, url_fetcher.py
│   ├── preprocessing/            # clean.py, tokenizer.py, leakage.py
│   ├── features/                 # bow_tfidf.py
│   ├── models/                   # ml_models.py, mlp.py
│   ├── evaluation/               # metrics.py
│   └── pipeline.py               # Chạy toàn bộ: data -> features -> TN1..TN4 -> kết quả
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_ml_baselines.ipynb
│   └── 04_deep_learning.ipynb
│
├── bao_cao_ket_qua/              # Báo cáo kết quả chi tiết từng thành viên (TV1 -> TV4)
├── models/                       # Vectorizer (.pkl), ML models (.pkl), mlp.pt, *_thresholds.json
│
├── outputs/
│   ├── figures/                  # 6 biểu đồ: EDA, so sánh mô hình, DL learning curves, F1 35 nhãn, phân tích lỗi
│   └── tables/                   # experiments.csv, error_analysis_by_slice.csv, error_cases_sample.csv
│
├── app/
│   └── streamlit_app.py          # Ứng dụng demo Streamlit (ML + MLP)
│
├── reports/
│   ├── bao_cao.pdf
│   ├── slides.pdf
│   └── demo_backup.mp4           # Video dự phòng
│
└── tests/                        # 34 unit tests (crawler_and_merge, preprocessing, metrics, models)
```

**Quy ước chung**

- Định dạng dữ liệu: CSV UTF-8, các cột mô tả ở phần **Dữ liệu** bên dưới.
- Cột nhãn đa nhãn lưu dạng chuỗi ngăn cách bằng `|` (ví dụ `tien_hiep|huyen_huyen`), kèm 35 cột one-hot `label_*`.
- Cố định `RANDOM_STATE = 42` ở mọi nơi (đặt trong `src/config.py`).
- Chia dữ liệu **train/val/test** (`14.603` / `3.085` / `3.117`) trên **`20.805` mẫu** (`>= MIN_CLEAN_TOKENS = 5`) **trước** khi fit vectorizer, tránh rò rỉ dữ liệu. Với đa nhãn dùng **iterative stratification** (`IterativeStratification`) để giữ phân bố nhãn; lưu kết quả chia vào cột `split`.
- Phân công công việc và quyền phụ trách từng tệp cho 4 thành viên (`TV1 - Văn Mỹ Tâm`, `TV2 - Nguyễn Thùy Dương`, `TV3 - Điểu Xuân Hoàng`, `TV4 - Mạch Hồng Hải`) được ghi rõ tại [PHAN_CONG.md](PHAN_CONG.md).

---

## Dữ liệu

### Dữ liệu thô (`data/raw/`)

Tổng hợp từ 4 nguồn (mỗi nguồn lưu bản ghi duy nhất theo URL): `webtruyen_raw.csv` (`18.739` dòng từ 42 chuyên mục), `truyenfull_raw.csv` (`2.121` dòng từ 10 chuyên mục thiếu mẫu), `metruyenchu_raw.csv` (`420` dòng), `webnovel_raw.csv` (`247` dòng) $\rightarrow$ **`21.527` dòng thô**.

| Cột | Kiểu | Mô tả |
|---|---|---|
| `id` | str | Mã duy nhất của truyện (`ST_0001` $\rightarrow$ `ST_20815`) |
| `title` | str | Tên truyện |
| `author` | str | Tác giả (nếu có) |
| `summary` | str | Phần giới thiệu/tóm tắt truyện, **là input chính của mô hình** |
| `genres_raw` | str | Các thẻ thể loại gốc trên web, ngăn cách bằng `\|` |
| `url` | str | Đường dẫn trang truyện |
| `source` | str | Tên website nguồn (`wetruyen.com`, `truyenfull.live`, `metruyenchu.com.vn`, `webnovel.vn`) |
| `crawl_date` | date | Ngày crawl |

### Dữ liệu đã xử lý (`data/processed/stories.csv`)

Gồm các cột trên, thêm:

| Cột | Kiểu | Mô tả |
|---|---|---|
| `genres` | str | Nhãn sau chuẩn hóa, ngăn cách bằng `\|` (ví dụ `tien_hiep\|huyen_huyen`) |
| `n_labels` | int | Số nhãn của truyện (Label cardinality trung bình `3.0595`) |
| `n_words` | int | Số từ của `summary` |
| `label_<tên_nhãn>` | 0/1 | Một cột one-hot cho mỗi nhãn trong 35 nhãn chuẩn (`label_ngon_tinh`, ..., `label_khac`) |

### Dữ liệu sau tiền xử lý (`data/processed/stories_clean.csv`)

Gồm các cột của `stories.csv`, thêm:

| Cột | Kiểu | Mô tả |
|---|---|---|
| `summary_clean` | str | `summary` sau khi làm sạch, tách từ dính hoa/thường và bỏ rò rỉ nhãn |
| `tokens` | str | Văn bản đã tách từ bằng `underthesea`, bỏ stopwords |
| `split` | str | `train` (`14.603`) / `val` (`3.085`) / `test` (`3.117`) |

### Quy tắc chuẩn hóa nhãn

- Chuẩn hóa 42 thẻ gốc $\rightarrow$ **35 nhãn chuẩn** qua `GENRE_MAPPING` (`src/crawl/sources.py`):
  - Hợp nhất **3 cặp đồng trục ngữ nghĩa**: `Đô Thị + Hiện Đại -> hien_dai`, `Xuyên Không + Xuyên Nhanh -> xuyen_khong`, `Lịch Sử + Dã Sử -> lich_su`.
  - Duy trì **32 nhãn riêng biệt** (chuẩn hóa `Truyện Teen -> hoc_duong`, giữ riêng `Dị Năng`/`Mạt Thế`/`Khoa Huyễn`, `Cung Đấu`/`Gia Đấu`, `Huyền Huyễn`/`Dị Giới`/`Thám Hiểm`, `Tổng tài`/`Nữ Phụ`, `Quân Sự`/`Quan Trường`, `Đoản Văn`/`Tiểu Thuyết`/`Khác`).
  - Loại bỏ **4 thẻ nguồn gốc quốc gia / địa lý** (`Việt Nam`, `Light Novel`, `Đông Phương`, `Phương Tây`) và thẻ phi hư cấu (`Phát triển bản thân`, `Tâm linh`, `Kinh doanh`, `Review sách`).
- Loại `111` / `20.926` bản ghi không còn nhãn hợp lệ, giữ lại **`20.815` mẫu hợp lệ**.

---

## Các bước thực hiện chi tiết

### Bước 1. Thu thập đa nguồn và chuẩn hóa 35 nhãn (TV1)
- **Nguồn chính:** `wetruyen.com` (`18.739` bản ghi URL duy nhất $\rightarrow$ `18.617` truyện duy nhất nội bộ).
- **Nguồn bổ sung nhãn thiếu:** `truyenfull.live` (`2.121` bản ghi từ 10 nhãn thiếu), `metruyenchu.com.vn` (`420` truyện có văn án thật), `webnovel.vn` (`247` bản ghi). Tổng hợp `21.527` bản ghi thô $\rightarrow$ `20.926` duy nhất.
- Gộp `42` thẻ gốc $\rightarrow$ **`35` nhãn chuẩn**, loại `111` bản ghi không còn nhãn hợp lệ và chốt **`20.815` mẫu** vào `data/processed/stories.csv`.

### Bước 2. Khám phá dữ liệu đa nhãn — EDA (`notebooks/01_eda.ipynb` — TV1)
- Thống kê `label cardinality = 3.0595`, `label density = 0.0874`, phân bố `35` nhãn (`71` mẫu `quan_truong` đến `9.649` mẫu `ngon_tinh`), ma trận đồng xuất hiện `35×35`, biểu đồ `outputs/figures/eda_overview.png` và bảng `%` nhiễu văn bản gốc theo `4` nguồn.

### Bước 3. Tiền xử lý tiếng Việt và chống rò rỉ nhãn (`notebooks/02_preprocessing.ipynb` — TV2)
- Làm sạch Unicode NFC (`1.034 -> 0`), tách dính ranh giới hoa/thường & `số -> hoa` (`772 -> 0`, hoa/thường thuần túy `545 -> 0`), xóa CJK (`856 -> 0`) & footer bản quyền (`125 -> 0`), chuẩn hóa `rn`, cắt header (`2.958 -> 0`) & `METADATA_VALUE_RE`, xóa `LEAKAGE_KEYWORDS` (`9.436 -> 2`), tách từ `underthesea` + `125` stopwords (giữ `12` đại từ), lọc `MIN_CLEAN_TOKENS = 5` (`20.815 -> 20.805`) và kiểm tra `%` đầu vào `tokens` theo `4` nguồn.

### Bước 4. Chia tập phân tầng và trích xuất TF-IDF dùng chung (`notebooks/02_preprocessing.ipynb` — TV2)
- Chia phân tầng đa nhãn (`IterativeStratification`) **trước** khi biến đổi văn bản thành `train` (`14.603`), `val` (`3.085`), `test` (`3.117`).
- Fit duy nhất `TfidfVectorizer` (`10.000` chiều, `1–2` gram, `sublinear_tf=True`) **chỉ trên tập `train` (`14.603`)**, lưu ra `models/tfidf_vectorizer.pkl` dùng chung cho cả nhóm ML và Deep Learning `MLP`.

### Bước 5. Huấn luyện mô hình và tối ưu ngưỡng (`notebooks/03`, `04` — TV3, TV4)
- Huấn luyện `TN1_multinomial_nb` (`alpha=0.1`), `TN2_linear_svm` (`C=0.1, cal=Platt cv=3, cw=None`), `TN3_logistic_regression` (`C=5.0, cw=None`), `TN4_mlp` (`MLP(512, 256), drop=0.5, in_drop=0.3, lr=1e-3, wd=1e-2, pw=sqrt(3.5)` trên TF-IDF).
- Chọn siêu tham số và checkpoint theo `Macro PR-AUC` trên `val`, tối ưu ngưỡng riêng `35` nhãn (`0.05..0.85`, `81` điểm) trên `val`.

### Bước 6. Đánh giá mô hình và phân tích lỗi (`notebooks/03`, `04` — TV3, TV4)
- Đánh giá 1 lần trên tập `test` (`3.117` mẫu) với bộ độ đo đa nhãn (`Micro-F1`, `Macro-F1`, `Samples-F1`, `PR-AUC`, `Hamming Loss`), lưu `outputs/tables/experiments.csv`.
- Kiểm định Bootstrap 95% CI cho `4` mô hình, phân tích ma trận cặp nhãn `35×35`, `12` ca lỗi mẫu, trọng số từ khóa `coef_`, lát cắt dữ liệu và độ nhạy ngưỡng `trong_sinh`.

### Bước 7. Ứng dụng demo (`app/streamlit_app.py`, `src/crawl/url_fetcher.py` — TV4)
- Nhập tóm tắt hoặc dán URL truyện để trích văn án $\rightarrow$ dự đoán đa nhãn **35 thể loại** với 4 mô hình, hiển thị Top-5 từ khóa đóng góp, đối chiếu thẻ gốc trên web (khi lấy từ URL) và xem phân tích/EDA theo lựa chọn.

---

## Luồng dữ liệu giữa các bước

```text
4 nguồn raw CSV (webtruyen + truyenfull + metruyenchu + webnovel = 21.527 dòng thô duy nhất URL)
   └─(TV1 merge_data: khử trùng + chuẩn hóa 42 -> 35 nhãn)→ data/processed/stories.csv (20.815 mẫu)
        └─(TV2 preprocessing: NFC + split_case_boundaries + leakage + underthesea)→ data/processed/stories_clean.csv (20.805 mẫu)
             ├─(TV3 ML)─── Multinomial NB / Linear SVM / LogReg (TN1–TN3) ─┐
             └─(TV4 DL)─── MLP (TF-IDF) (TN4) ─────────────────────────────┼─→ metrics + error analysis ─→ experiments.csv
                                                                           └─→ models/ (.pkl + mlp.pt) ─→ app/streamlit_app.py
```
