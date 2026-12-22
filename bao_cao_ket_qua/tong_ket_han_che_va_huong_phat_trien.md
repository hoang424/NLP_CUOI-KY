# Báo cáo Tổng kết Hệ thống: Giải thích Kỹ thuật, Hạn chế và Hướng phát triển

Tài liệu này tổng hợp kết quả toàn hệ thống phân loại đa nhãn **35 thể loại truyện tiếng Việt** từ văn án giới thiệu, giải thích các phát hiện thực nghiệm trọng tâm và hệ thống hóa những hạn chế cùng hướng phát triển tiếp theo (phục vụ Chương 3.2 và Chương 4 của báo cáo tổng kết).

---

## 1. Tổng kết kết quả đạt được toàn hệ thống

- **Dữ liệu đa nguồn và bộ nhãn chuẩn (`TV1`):** Tổng hợp **`21.527`** bản ghi thô từ 4 nguồn (`wetruyen.com`, `truyenfull.live`, `metruyenchu.com.vn`, `webnovel.vn`), khử trùng liên nguồn còn `20.926` truyện và chuẩn hóa `42` thẻ gốc thành **`35` nhãn chuẩn**, xuất [stories.csv](../data/processed/stories.csv) gồm **`20.815` truyện hợp lệ** (`label cardinality = 3.0595`, `label density = 0.0874`).
- **Tiền xử lý chống rò rỉ nhãn và biểu diễn dùng chung (`TV2`):** Làm sạch Unicode `NFC`, tách dính hoa/thường và số–chữ, loại chữ Hán CJK (`856 -> 0`), footer bản quyền (`125 -> 0`), cắt khối header `"Thể loại:"` (`2.958 -> 0`) và xóa cụm từ rò rỉ nhãn `LEAKAGE_KEYWORDS` (`9.436 -> 2`); tách từ tiếng Việt bằng `underthesea` kết hợp `125` stopwords (giữ `12` đại từ nhân xưng) và lọc tối thiểu `5` token để thu được **`20.805` mẫu** chia phân tầng đa nhãn (`train = 14.603`, `val = 3.085`, `test = 3.117`) trong [stories_clean.csv](../data/processed/stories_clean.csv). Không gian đặc trưng **`TF-IDF (1, 2)-gram 10.000 chiều`** ([tfidf_vectorizer.pkl](../models/tfidf_vectorizer.pkl)) được fit duy nhất trên tập `train` và dùng chung cho toàn bộ các mô hình ML và Deep Learning.
- **Đối chiếu 4 mô hình chính trên tập Test (`3.117` mẫu — [experiments.csv](../outputs/tables/experiments.csv)):**

| Mã thí nghiệm | Mô hình (trên `TF-IDF 10.000`) | `Macro-F1` | `Micro-F1` | `Samples-F1` | `Macro PR-AUC` | `Subset Accuracy` | `Hamming Loss` |
|---|---|---:|---:|---:|---:|---:|---:|
| `TN1_multinomial_nb` | Multinomial NB | 0.3659 | 0.5163 | 0.4942 | 0.3402 | 0.0167 | 0.1117 |
| `TN2_linear_svm` | **Linear SVM (Platt `cv=3`)** | **0.4132** | **0.5503** | **0.5288** | **0.3963** | 0.0231 | **0.0973** |
| `TN3_logistic_regression` | Logistic Regression | 0.4034 | 0.5348 | 0.5130 | 0.3806 | 0.0231 | 0.1016 |
| `TN4_mlp` | MLP (`512 -> 256`) | 0.3815 | 0.5308 | 0.5163 | 0.3573 | **0.0327** | 0.1025 |

- **Độ tin cậy thống kê (Bootstrap 95% CI, `1.000` lần lặp):** Hiệu số `Macro-F1` theo cặp có khoảng tin cậy 95% dương hoàn toàn ở cả ba cặp `Linear SVM - MLP` (`[+0.0196, +0.0447]`), `Logistic Regression - MLP` (`[+0.0069, +0.0365]`) và `MLP - Multinomial NB` (`[+0.0034, +0.0287]`); trong khi `Linear SVM - Logistic Regression` (`[-0.0020, +0.0227]`) nghiêng nhẹ về `Linear SVM`.
- **Ứng dụng thực tế và kiểm thử (`TV4`):** Hoàn thiện ứng dụng web Streamlit **Văn Lục** ([app/streamlit_app.py](../app/streamlit_app.py), [.streamlit/config.toml](../.streamlit/config.toml)) hỗ trợ cả nhập văn bản trực tiếp lẫn trích xuất văn án từ đường dẫn URL ([src/crawl/url_fetcher.py](../src/crawl/url_fetcher.py)), giải thích Top-5 từ khóa đóng góp cho từng thể loại dự đoán, đối chiếu thẻ gốc trên trang web và trình bày phân tích theo lựa chọn. Toàn bộ hệ thống vượt qua **34/34 unit tests** (`pytest tests/ -v`) cùng kiểm thử giao diện tương tác `AppTest`.

---

## 2. Giải thích các phát hiện kỹ thuật trọng tâm

1. **Tại sao cố định một không gian `TF-IDF (10.000)` dùng chung cho cả ML và Deep Learning:**
   - Khi mọi mô hình nhận cùng một ma trận đầu vào, sự chênh lệch về `Macro-F1`, `Micro-F1`, `Macro PR-AUC` hay `Subset Accuracy` phản ánh đúng năng lực học của từng họ thuật toán (`Bayes` giả định độc lập có điều kiện, `Linear SVM` tối đa hóa lề tuyến tính, `Logistic Regression` tối ưu log-likelihood tuyến tính, `MLP` học kết hợp phi tuyến qua tầng ẩn) thay vì bị nhiễu do khác biệt biểu diễn văn bản.
2. **Tại sao mô hình tuyến tính dẫn đầu về `Macro-F1`, còn `MLP` cao nhất về `Subset Accuracy`:**
   - Trong không gian thưa chiều cao (`10.000` chiều `TF-IDF`) với cỡ mẫu huấn luyện `14.603` truyện và nhiều nhãn hiếm (`< 200` mẫu dương), các mô hình tuyến tính có điều chuẩn (`Linear SVM C=0.1`, `Logistic Regression C=5.0`) ánh xạ trực tiếp trọng số từng n-gram đặc thù tới từng lớp nên khái quát hóa tốt ở nhóm nhãn ít mẫu (`Macro-F1 = 0.4132` và `0.4034`).
   - Ngược lại, **`MLP (512, 256)`** chia sẻ hai tầng ẩn biểu diễn chung cho cả `35` đầu ra, giúp nắm bắt tương tác đồng xuất hiện giữa các cặp thể loại quen thuộc (`ngon_tinh`, `co_dai`, `hien_dai`, `sung`, `tien_hiep`) nên đạt **`Subset Accuracy = 0.0327`** (khớp trọn bộ nhãn nhiều nhất, vượt mức `0.0231` của `Linear SVM` và `Logistic Regression`) và vượt `Logistic Regression` ở `Samples-F1` (`0.5163` so với `0.5130`).
3. **Tại sao `val_loss` của `MLP` chạm đáy ở epoch 4 (`0.3460`) nhưng checkpoint tốt nhất lại nằm ở epoch 15 (`val Macro PR-AUC = 0.3540`):**
   - Trong bài toán đa nhãn mất cân bằng dùng `BCEWithLogitsLoss`, từ giữa quá trình huấn luyện mạng bắt đầu gia tăng độ tự tin (*overconfident*) trên các mẫu khó hoặc nhiễu nhãn nên hàm mất mát xác suất tuyệt đối tăng nhẹ (`0.3460 -> 0.3894`), nhưng thứ tự xếp hạng xác suất tương đối giữa truyện dương và truyện âm (`PR-AUC`) vẫn tiếp tục cải thiện đến epoch 15 (`0.3540`). Do quyết định nhị phân cuối cùng được hiệu chỉnh lại bằng bộ ngưỡng tối ưu riêng cho 35 lớp (`tune_per_label_thresholds`), chọn checkpoint theo **`val Macro PR-AUC`** độc lập ngưỡng là lựa chọn đúng về mặt thuật toán.
4. **Cách hiểu đúng `Subset Accuracy` và `Hamming Loss` trong bài toán đa nhãn 35 lớp:**
   - Với `35` nhãn và trung bình `3.06` nhãn/truyện, dự đoán khớp đồng thời toàn bộ tập nhãn (`Subset Accuracy = 2.3%–3.3%`) là chỉ tiêu rất khắt khe vì chỉ sai 1 trong 35 nhãn đã tính là `0`.
   - Về `Hamming Loss`, do mật độ nhãn dương toàn tập chỉ là **`8.74%`** (`91.26%` phần tử nhãn bằng `0`), một bộ dự đoán rỗng gán toàn bộ bằng `0` (không bắt được thể loại nào, `F1 = 0`) vẫn tự nhiên đạt `Hamming Loss = 0.0874` thấp hơn các mô hình thật (`0.0973–0.1117`). Vì vậy, bộ độ đo trọng tâm để so sánh mô hình là `Macro-F1`, `Micro-F1`, `Samples-F1` và `Macro PR-AUC`.
5. **Vai trò bổ trợ của hai mô hình khi phân tích lỗi và giải thích:**
   - Toàn bộ bảng phân tích lỗi theo lớp ([ml_f1_per_label.png](../outputs/figures/ml_f1_per_label.png)), ma trận cặp nhãn nhầm ([error_confusion_pairs.png](../outputs/figures/error_confusion_pairs.png)) và 12 ca lỗi mẫu ([error_cases_sample.csv](../outputs/tables/error_cases_sample.csv)) đều thống nhất dùng mô hình ML tốt nhất **`Linear SVM (TF-IDF)`**.
   - Riêng thống kê trọng số từ khóa toàn cục sử dụng **`Logistic Regression`** vì `LinearSVC` được bọc qua `CalibratedClassifierCV(cv=3)` (3 fold hiệu chỉnh Platt không xuất một vector `coef_` đơn nhất để diễn giải trực tiếp).

---

## 3. Hạn chế của hệ thống hiện tại

Các phân tích định lượng từ EDA, kiểm định đầu vào sau tiền xử lý (`tokens`) và đánh giá lỗi trên `3.117` mẫu Test chỉ ra 3 hạn chế cốt lõi sau:

1. **Giới hạn thông tin tự nhiên của văn án giới thiệu và sự pha trộn nhãn hình thức trong hệ nhãn:**
   - Văn án ngắn **`<100 từ`** (`n=666`, trung bình `71.0` từ) chỉ đạt `Linear SVM Micro-F1 = 0.4921` (`MLP = 0.4642`), thấp hơn hơn `10` điểm `%` so với nhóm **`>250 từ`** (`n=808`, `SVM Micro-F1 = 0.5991`, `MLP = 0.5845`). Tương tự, những văn án viết theo lối trích thoại, ẩn dụ hoặc triết lý (như `ST_1226` *Soán Đường*) chứa quá ít tín hiệu từ vựng thể loại.
   - Một số nhãn mô tả **hình thức/dung lượng tác phẩm** thay vì nội dung cốt truyện như `tieu_thuyet` (`F1 = 0.0840`, `n=116`) và `doan_van` (`F1 = 0.2234`, `n=165`) rất khó phân định chỉ qua vài câu giới thiệu.
2. **Phân phối đuôi dài (*long-tail*), chồng lấn nhãn sắc thái và tình trạng gắn thiếu nhãn gốc trên web truyện:**
   - Số lượng mẫu chênh lệch tự nhiên hơn `135` lần giữa nhãn phổ biến nhất (`ngon_tinh = 9.642` trên tập sạch / `9.649` trên tập hợp nhất) và nhãn hiếm nhất (`quan_truong = 71`, Test `n=11`, `F1 = 0.1818`). Lưu ý rằng trên tập Test ([error_analysis_by_slice.csv](../outputs/tables/error_analysis_by_slice.csv)), 3 nguồn bổ sung (`truyenfull.live n=70`, `metruyenchu.com.vn n=5`, `webnovel.vn n=4`) có điểm số thấp hơn `wetruyen.com` chủ yếu do được thu thập chuyên biệt cho 10 thể loại hiếm/khó nhất và có cỡ mẫu kiểm tra nhỏ, chứ chưa đủ căn cứ kết luận do khác biệt văn phong nguồn.
   - Trên `Linear SVM`, phần lớn cặp `False Positive` lớn nhất rơi vào các thẻ sắc thái thường đồng xuất hiện (`ngon_tinh -> nu_cuong = 475`, `ngon_tinh -> hai_huoc = 366`, `co_dai -> nu_cuong = 364`, `ngon_tinh -> nguoc = 337`, `ngon_tinh -> doan_van = 319`), cộng thêm tình trạng người đăng web gắn thiếu nhãn gốc (như `ST_0061` có nội dung hệ thống rõ ràng nhưng thiếu `he_thong`) và mục tiêu tối ưu ngưỡng theo `Macro-F1`, khiến số nhãn dự đoán trung bình cao hơn nhãn gốc (`4.41–4.93` so với `3.16` nhãn/truyện; trên `MLP`, `FP_only = 31.6%`, `Both = 47.9%`).
   - Về mặt làm sạch, dù pipeline đã đưa Unicode `NFD`, chữ Hán `CJK`, footer bản quyền tiếng Anh, lỗi `rn`, header `"Thể loại:"` và toàn bộ 17 từ khóa metadata (`editor`, `converter`, `beta`, `dịch_giả`...) về `0.00%` trong đầu vào mô hình (`tokens`), vẫn còn tồn dư nhỏ gồm mẫu câu dẫn *"Bạn đang đọc truyện ... của tác giả ..."* (`758` văn án trong `summary_clean`), vài tên tài khoản/nhóm dịch cá biệt (`ngocquynh520` ở `105` truyện lọt Top-8 `coef_` của `ngon_tinh`, cụm `nhóm dịch` ở `quan_truong`) và vài hư từ phổ thông (`cái`, `làm` ở `lich_su`) chưa có trong bộ 125 stopwords.
3. **Giới hạn ngữ cảnh của biểu diễn túi từ (`TF-IDF (1, 2)-gram`) và cơ chế phân loại độc lập từng nhãn:**
   - Biểu diễn `TF-IDF (1, 2)-gram` xử lý rời rạc từng cụm 1–2 từ nên chưa nắm bắt được quan hệ ngữ nghĩa tầm xa, cấu trúc phủ định hoặc diễn biến cốt truyện qua nhiều câu; đồng thời chiến lược *One-vs-Rest* ở nhóm mô hình tuyến tính chưa mô hình hóa trực tiếp ràng buộc đồng xuất hiện giữa `35` nhãn.
   - Ở tầng tiện ích ứng dụng, module [src/crawl/url_fetcher.py](../src/crawl/url_fetcher.py) dùng `requests` thuần HTTP nên chưa thực thi JavaScript trên các trang SPA dựng động hoặc vượt tường lửa chống bot (`403`/`429`), dù giao diện vẫn chuyển hướng an toàn về chế độ dán văn bản thủ công.

---

## 4. Hướng phát triển tiếp theo

1. **Mở rộng sang đầu vào đa tầng (`Tựa đề + Văn án + ~10.000 chữ đầu truyện`) và tách nhóm nhãn hình thức:**
   - Vượt khỏi giới hạn chỉ đọc văn án tóm tắt bằng cách kết hợp **tựa đề truyện đã qua lọc rò rỉ nhãn**, **văn án giới thiệu** và **phần nội dung mở đầu tác phẩm (khoảng 3–5 chương đầu, tương đương ~10.000 chữ đầu)** theo kiến trúc nhiều nhánh có trọng số riêng. Cách kết hợp này vừa cung cấp đầy đủ bối cảnh thế giới, lời thoại và tình tiết cho các văn án ngắn hoặc ẩn dụ, vừa không làm loãng tín hiệu cô đọng của văn án ở những truyện mở đầu chậm. Khảo sát sơ bộ trên tập `Validation` (`3.085` mẫu, `Logistic Regression C=5.0`) cho thấy chỉ riêng việc ghép thêm **tựa đề đã qua `remove_label_leakage()`** đã giúp tăng `Macro PR-AUC = 0.3777 -> 0.3965` (`+0.0188`), `Macro-F1 = 0.4235 -> 0.4337` (`+0.0102`) và `Micro-F1 = 0.5467 -> 0.5626` (`+0.0159`) — đồng thời vẫn cần giữ bước lọc rò rỉ vì `9.43%` (`1.962`) tựa đề gốc chứa thẳng tên thể loại.
   - Tách riêng nhóm thẻ hình thức/dung lượng (`tieu_thuyet`, `doan_van` — vốn có thể suy trực tiếp từ siêu dữ liệu tổng số chương hoặc tổng số chữ) ra khỏi bài toán phân loại thể loại nội dung.
2. **Tăng cường dữ liệu nhãn hiếm, xử lý mất cân bằng/nhãn thiếu và lọc nốt nhiễu câu dẫn nhỏ:**
   - Thu thập bổ sung có mục tiêu cho các nhóm nhãn đáy (`quan_truong`, `tham_hiem`, `quan_su`, `nu_phu`, `kiem_hiep`); kết hợp hàm mất mát chuyên trị mất cân bằng đa nhãn và nhãn dương gắn thiếu (*Asymmetric Loss*, *Focal Loss*) cùng cơ chế khai thác cấu trúc đồng xuất hiện `35×35` (*Classifier Chains* hoặc *Label Graph Attention*) để kiểm soát hiện tượng dự đoán thừa nhãn sắc thái.
   - Bổ sung quy tắc cắt mẫu câu dẫn cố định (*"Bạn đang đọc truyện..."*), lọc tên tài khoản dạng chữ ghép số (`[a-z]+\d{2,}` như `ngocquynh520`), cụm danh xưng nhóm dịch và cập nhật các hư từ chung (`cái`, `làm`) vào danh sách stopwords.
3. **Tinh chỉnh mô hình ngôn ngữ tiền huấn luyện tiếng Việt gắn với kiến trúc xử lý văn bản dài và mở rộng ứng dụng:**
   - Khi có tài nguyên GPU, tinh chỉnh các mô hình Transformer tiếng Việt (`PhoBERT`, `ViDeBERTa`); đặc biệt để xử lý đầu vào mở rộng ~10.000 chữ vượt cửa sổ `256–512` token của Transformer tiêu chuẩn, áp dụng kiến trúc **phân đoạn kết hợp tổng hợp chú ý (*Chunking + Attention Pooling* / *Hierarchical Transformer*)** hoặc mô hình lai kết hợp nhánh `TF-IDF` toàn cục trên `10.000` chữ với nhánh biểu diễn ngữ nghĩa sâu.
   - Trên ứng dụng **Văn Lục**, bổ sung chế độ tải lên tệp `.csv` / nhiều văn án để phân loại hàng loạt và xuất kết quả, lưu lịch sử kiểm tra và tích hợp tùy chọn trình duyệt không giao diện (*headless browser*) cho các trang truyện render động bằng JavaScript.
