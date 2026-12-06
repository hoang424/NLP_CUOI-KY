# Thư mục Báo cáo Kết quả theo từng Thành viên (`bao_cao_ket_qua/`)

Thư mục này lưu lại **toàn bộ phần việc đã làm, cơ sở logic chuẩn hóa nhãn, phương pháp kỹ thuật, kiểm tra chất lượng dữ liệu, sản phẩm đầu ra và số liệu thực tế** của từng thành viên (TV1–TV4) theo đúng ranh giới pipeline, dùng để tổng hợp vào báo cáo PDF ([reports/bao_cao.pdf](../reports/bao_cao.pdf)) và slide thuyết trình ([reports/slides.pdf](../reports/slides.pdf)).

## Danh sách báo cáo và trạng thái thực hiện

| Thành viên | File báo cáo | Mảng phụ trách (theo ranh giới pipeline) | Trạng thái hiện tại |
|---|---|---|---|
| **TV1** | [01_tv1_thu_thap_va_eda.md](01_tv1_thu_thap_va_eda.md) | Thu thập 4 nguồn, Bảng 42 thẻ + định nghĩa, Chuẩn hóa 35 nhãn, EDA & Kiểm tra văn bản gốc (`summary`) | **Đã hoàn thành** (`21.527` thô $\rightarrow$ `20.815` mẫu trong `stories.csv`, `eda_overview.png`) |
| **TV2** | [02_tv2_tien_xu_ly_va_dac_trung.md](02_tv2_tien_xu_ly_va_dac_trung.md) | Tiền xử lý tiếng Việt (`clean`, `leakage`, `underthesea`), Lọc `< 5` token, Chia tập, Kiểm tra đầu vào `tokens` (`10` mẫu + `%` 4 nguồn) & TF-IDF dùng chung | **Đã hoàn thành** (`stories_clean.csv`: `20.805` mẫu, `train=14.603`, `val=3.085`, `test=3.117`; `13` tests; `tfidf_vectorizer.pkl`) |
| **TV3** | [03_tv3_mo_hinh_ml_truyen_thong.md](03_tv3_mo_hinh_ml_truyen_thong.md) | 3 mô hình ML truyền thống trên cùng `TF-IDF` (`Linear SVM`, `Logistic Regression`, `Multinomial NB`) & Bộ độ đo 35 nhãn | **Đã hoàn thành** (`Linear SVM`: `Macro-F1 = 0.4132`, `Micro-F1 = 0.5503`, `Samples-F1 = 0.5288`, `Macro PR-AUC = 0.3963`) |
| **TV4** | [04_tv4_deep_learning_va_ung_dung.md](04_tv4_deep_learning_va_ung_dung.md) | Deep Learning (`MLP (TF-IDF)`), Bootstrap 95% CI, Slice Error Analysis & Ứng dụng Streamlit (nhập văn bản + dán URL) | **Đã hoàn thành** (`MLP`: `Macro-F1 = 0.3815`, `Micro-F1 = 0.5308`, `Samples-F1 = 0.5163`, `Macro PR-AUC = 0.3573`, `app/streamlit_app.py`) |
| **Tổng kết** | [05_tong_ket_han_che_va_huong_phat_trien.md](05_tong_ket_han_che_va_huong_phat_trien.md) | Tổng kết hệ thống, Giải thích các phát hiện kỹ thuật, Hạn chế & Hướng phát triển | **Đã hoàn thành** (tổng hợp đủ số liệu kiểm định, giải thích thuật toán & 4 hướng phát triển kèm bằng chứng) |

## Lệnh kiểm tra nhanh hệ thống

```powershell
# 1. Chạy toàn bộ kiểm thử đơn vị (34 tests)
.\.venv\Scripts\python.exe -m pytest tests/ -v

# 2. Khởi chạy ứng dụng Demo Streamlit
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py
```

Kết quả các mô hình được lưu tại [outputs/tables/experiments.csv](../outputs/tables/experiments.csv) và các biểu đồ tại `outputs/figures/`.
