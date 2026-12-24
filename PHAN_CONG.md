# Phân công công việc nhóm (Đề 11: Phân loại thể loại văn học / truyện tiếng Việt)

Tài liệu này ghi rõ phạm vi công việc, thư mục/tệp phụ trách và phần báo cáo tương ứng của **4 thành viên** trong nhóm, đồng bộ với mục **Phụ lục 2** trong báo cáo đồ án.

## Bảng tổng quan phân công

| Thành viên | MSSV | Mảng phụ trách chính | Thư mục / File phụ trách | Báo cáo kết quả | Phần báo cáo PDF |
|---|---|---|---|---|---|
| **TV1 - Nguyễn Thùy Dương** | `31241024100` | Thu thập đa nguồn, khử trùng, chuẩn hóa 35 nhãn & EDA | `src/crawl/sources.py`, `src/crawl/crawler.py`, `src/crawl/merge_data.py`, `data/raw/*`, `data/processed/stories.csv`, `notebooks/01_eda.ipynb`, `outputs/figures/eda_overview.png`, `tests/test_crawler_and_merge.py` | `bao_cao_ket_qua/01_tv1_thu_thap_va_eda.md` | Chương 1 (`1.1`, `1.2`), Chương 2 (`2.2`) |
| **TV2 - Văn Mỹ Tâm** | `31241024570` | Tiền xử lý tiếng Việt, chống rò rỉ nhãn, chia tập & TF-IDF dùng chung | `src/preprocessing/*`, `src/features/bow_tfidf.py`, `data/stopwords/vietnamese_stopwords.txt`, `data/processed/stories_clean.csv`, `models/tfidf_vectorizer.pkl`, `notebooks/02_preprocessing.ipynb`, `tests/test_preprocessing.py` | `bao_cao_ket_qua/02_tv2_tien_xu_ly_va_dac_trung.md` | Chương 1 (`1.3`), Chương 2 (`2.3`), Phụ lục |
| **TV3 - Điểu Xuân Hoàng** | `31231024606` | 3 mô hình ML truyền thống, độ đo đánh giá & phân tích lỗi ML | `src/models/ml_models.py`, `src/evaluation/metrics.py`, `models/multinomial_nb.pkl`, `models/linear_svm.pkl`, `models/logistic_regression.pkl`, `models/ml_thresholds.json`, `notebooks/03_ml_baselines.ipynb`, `outputs/tables/experiments.csv`, `outputs/tables/error_cases_sample.csv`, `outputs/figures/ml_f1_per_label.png`, `outputs/figures/error_confusion_pairs.png`, `tests/test_metrics.py` | `bao_cao_ket_qua/03_tv3_mo_hinh_ml_truyen_thong.md` | Chương 2 (`2.1`), Chương 3 (`3.1.1`, `3.2`) |
| **TV4 - Mạch Hồng Hải** | `31241025432` | Mô hình `MLP (TF-IDF)`, đối chiếu ML–DL, pipeline tổng & ứng dụng Văn Lục | `src/models/mlp.py`, `src/pipeline.py`, `src/crawl/url_fetcher.py`, `app/streamlit_app.py`, `.streamlit/config.toml`, `models/mlp.pt`, `models/dl_thresholds.json`, `notebooks/04_deep_learning.ipynb`, `outputs/tables/error_analysis_by_slice.csv`, `outputs/figures/dl_learning_curves.png`, `outputs/figures/all_models_comparison.png`, `outputs/figures/error_analysis_slices.png`, `tests/test_models.py` | `bao_cao_ket_qua/04_tv4_deep_learning_va_ung_dung.md`, `bao_cao_ket_qua/tong_ket_han_che_va_huong_phat_trien.md` | Chương 3 (`3.1.2`, `3.1.3`, `3.3`), Chương 4, Tài liệu tham khảo |

---

## 1. Thu thập đa nguồn, chuẩn hóa 35 nhãn & EDA — _TV1 - Nguyễn Thùy Dương_

| Công việc | File đầu ra |
|---|---|
| Thu thập dữ liệu từ 4 nguồn (`wetruyen.com`, `truyenfull.live`, `metruyenchu.com.vn`, `webnovel.vn`) | `src/crawl/sources.py`, `src/crawl/crawler.py`, `data/raw/*.csv` |
| Khử trùng liên nguồn và chuẩn hóa 42 thẻ gốc $\rightarrow$ 35 nhãn chuẩn (`20.815` mẫu) | `src/crawl/merge_data.py`, `data/processed/stories.csv` |
| Phân tích khám phá dữ liệu đa nhãn (EDA) và kiểm tra chất lượng văn bản gốc | `notebooks/01_eda.ipynb`, `outputs/figures/eda_overview.png` |
| Kiểm thử đơn vị phần thu thập, khử trùng và chuẩn hóa nhãn | `tests/test_crawler_and_merge.py` |
| Nhật ký kết quả Phần 1 | `bao_cao_ket_qua/01_tv1_thu_thap_va_eda.md` |

## 2. Tiền xử lý tiếng Việt, chia tập & trích xuất đặc trưng — _TV2 - Văn Mỹ Tâm_

| Công việc | File đầu ra |
|---|---|
| Làm sạch văn bản, xử lý nhiễu web và chống rò rỉ nhãn | `src/preprocessing/clean.py`, `src/preprocessing/leakage.py` |
| Tách từ tiếng Việt (`underthesea`) và lọc từ dừng (`125` từ dừng) | `src/preprocessing/tokenizer.py`, `data/stopwords/vietnamese_stopwords.txt` |
| Lọc mẫu quá ngắn, chia tập phân tầng (`train/val/test`) và xuất dữ liệu sạch (`20.805` mẫu) | `data/processed/stories_clean.csv`, `notebooks/02_preprocessing.ipynb` |
| Xây dựng bộ vector hóa TF-IDF `10.000` chiều dùng chung cho toàn bộ mô hình | `src/features/bow_tfidf.py`, `models/tfidf_vectorizer.pkl` |
| Kiểm thử đơn vị phần tiền xử lý và chống rò rỉ nhãn | `tests/test_preprocessing.py` |
| Nhật ký kết quả Phần 2 | `bao_cao_ket_qua/02_tv2_tien_xu_ly_va_dac_trung.md` |

## 3. Mô hình Machine Learning truyền thống & phân tích lỗi ML — _TV3 - Điểu Xuân Hoàng_

| Công việc | File đầu ra |
|---|---|
| Xây dựng và huấn luyện 3 mô hình ML (`Multinomial NB`, `Linear SVM`, `Logistic Regression`) | `src/models/ml_models.py`, `models/multinomial_nb.pkl`, `models/linear_svm.pkl`, `models/logistic_regression.pkl` |
| Tinh chỉnh siêu tham số và tối ưu ngưỡng quyết định cho 35 nhãn | `notebooks/03_ml_baselines.ipynb`, `models/ml_thresholds.json` |
| Cài đặt bộ độ đo đa nhãn và lưu bảng tổng hợp thực nghiệm | `src/evaluation/metrics.py`, `outputs/tables/experiments.csv` |
| Phân tích F1 theo nhãn, ma trận cặp nhãn nhầm lẫn, mẫu lỗi và từ khóa | `outputs/figures/ml_f1_per_label.png`, `outputs/figures/error_confusion_pairs.png`, `outputs/tables/error_cases_sample.csv` |
| Kiểm thử đơn vị module đánh giá độ đo | `tests/test_metrics.py` |
| Nhật ký kết quả Phần 3 | `bao_cao_ket_qua/03_tv3_mo_hinh_ml_truyen_thong.md` |

## 4. Deep Learning (`MLP (TF-IDF)`), đối chiếu hệ thống & ứng dụng Văn Lục — _TV4 - Mạch Hồng Hải_

| Công việc | File đầu ra |
|---|---|
| Xây dựng, huấn luyện mạng `MLP (TF-IDF)` và tối ưu ngưỡng | `src/models/mlp.py`, `notebooks/04_deep_learning.ipynb`, `models/mlp.pt`, `models/dl_thresholds.json` |
| Kiểm định Bootstrap 95% CI, phân tích phân khúc lỗi và so sánh 4 mô hình | `outputs/tables/error_analysis_by_slice.csv`, `outputs/figures/dl_learning_curves.png`, `outputs/figures/all_models_comparison.png`, `outputs/figures/error_analysis_slices.png` |
| Tích hợp pipeline đầu cuối từ dữ liệu đến kết quả thực nghiệm | `src/pipeline.py` |
| Xây dựng ứng dụng web demo **Văn Lục** (nhập văn bản và trích văn án từ URL) | `app/streamlit_app.py`, `src/crawl/url_fetcher.py`, `.streamlit/config.toml` |
| Kiểm thử đơn vị mô hình ML và MLP | `tests/test_models.py` |
| Nhật ký kết quả Phần 4 và tổng kết hạn chế, hướng phát triển | `bao_cao_ket_qua/04_tv4_deep_learning_va_ung_dung.md`, `bao_cao_ket_qua/tong_ket_han_che_va_huong_phat_trien.md` |

---

## Tham số dùng chung & Kiểm tra chạy

1. Toàn bộ hằng số dùng chung (`RANDOM_STATE = 42`, đường dẫn dữ liệu, `GENRE_LABELS`, `TFIDF_PARAMS`) được đặt tại `src/config.py`.
2. Chạy kiểm thử đơn vị: `.\.venv\Scripts\python.exe -m pytest tests/ -v` (**34 tests**).
3. Chạy ứng dụng demo: `.\.venv\Scripts\streamlit.exe run app/streamlit_app.py`.
