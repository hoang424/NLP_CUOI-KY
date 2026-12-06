# Báo cáo Tổng kết Hệ thống: Giải thích Kỹ thuật, Hạn chế và Hướng phát triển

Tài liệu này tổng hợp kết quả toàn hệ thống phân loại đa nhãn **35 thể loại truyện tiếng Việt** từ văn án giới thiệu, giải thích các phát hiện thực nghiệm trọng tâm và hệ thống hóa những hạn chế cùng hướng phát triển tiếp theo (phục vụ Chương 3.2 và Chương 4 của báo cáo tổng kết).

---

## 1. Tổng kết kết quả đạt được toàn hệ thống

- **Dữ liệu đa nguồn và bộ nhãn chuẩn (`TV1`):** Tổng hợp **`21.527`** bản ghi thô từ 4 nguồn (`webtruyen.vn`, `truyenfull.live`, `metruyenchu.com.vn`, `webnovel.vn`), khử trùng liên nguồn còn `20.926` truyện và chuẩn hóa `42` thẻ gốc thành **`35` nhãn chuẩn**, xuất [stories.csv](../data/processed/stories.csv) gồm **`20.815` truyện hợp lệ** (`label cardinality = 3.0595`, `label density = 0.0874`).
- **Tiền xử lý chống rò rỉ nhãn và biểu diễn dùng chung (`TV2`):** Làm sạch Unicode `NFC`, tách dính hoa/thường và số–chữ, loại chữ Hán CJK (`856 -> 0`), footer bản quyền (`125 -> 0`), cắt khối header `"Thể loại:"` (`2.958 -> 0`) và xóa cụm từ rò rỉ nhãn `LEAKAGE_KEYWORDS` (`9.436 -> 2`); tách từ tiếng Việt bằng `underthesea` kết hợp `125` stopwords (giữ `12` đại từ nhân xưng) và lọc tối thiểu `5` token để thu được **`20.805` mẫu** chia phân tầng đa nhãn (`train = 14.603`, `val = 3.085`, `test = 3.117`) trong [stories_clean.csv](../data/processed/stories_clean.csv). Không gian đặc trưng **`TF-IDF (1, 2)-gram 10.000 chiều`** ([tfidf_vectorizer.pkl](../models/tfidf_vectorizer.pkl)) được fit duy nhất trên tập `train` và dùng chung cho toàn bộ các mô hình ML và Deep Learning.
- **Đối chiếu 4 mô hình chính trên tập Test (`3.117` mẫu — [experiments.csv](../outputs/tables/experiments.csv)):**

| Mã thí nghiệm | Mô hình (trên `TF-IDF 10.000`) | `Macro-F1` | `Micro-F1` | `Samples-F1` | `Macro PR-AUC` | `Subset Accuracy` | `Hamming Loss` |
|---|---|---:|---:|---:|---:|---:|---:|
| `TN0_naive_baseline` | Naive Prior Baseline | 0.0202 | 0.2631 | 0.2481 | 0.0902 | 0.0000 | **0.0875** |
| `TN1_multinomial_nb` | Multinomial NB | 0.3659 | 0.5163 | 0.4942 | 0.3402 | 0.0167 | 0.1117 |
| `TN2_linear_svm` | **Linear SVM (Platt `cv=3`)** | **0.4132** | **0.5503** | **0.5288** | **0.3963** | 0.0231 | 0.0973 |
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
   - `Naive Prior Baseline` có `Hamming Loss = 0.0875` thấp hơn các mô hình thật (`0.0973–0.1117`) do mật độ nhãn dương toàn tập chỉ là **`8.74%`** (`91.26%` phần tử nhãn bằng `0`), nên chiến lược gần như không đoán nhãn dương tự nhiên đạt sai số từng ô thấp dù `Macro-F1` chỉ đạt `0.0202`. Vì vậy, bộ độ đo trọng tâm để so sánh mô hình là `Macro-F1`, `Micro-F1`, `Samples-F1` và `Macro PR-AUC`.
5. **Vai trò bổ trợ của hai mô hình khi phân tích lỗi và giải thích:**
   - Toàn bộ bảng phân tích lỗi theo lớp ([ml_f1_per_label.png](../outputs/figures/ml_f1_per_label.png)), lưới 35 ma trận nhầm lẫn ([ml_confusion_matrices.png](../outputs/figures/ml_confusion_matrices.png)), ma trận cặp nhãn nhầm ([error_confusion_pairs.png](../outputs/figures/error_confusion_pairs.png)) và 12 ca lỗi mẫu ([error_cases_sample.csv](../outputs/tables/error_cases_sample.csv)) đều thống nhất dùng mô hình ML tốt nhất **`Linear SVM (TF-IDF)`**.
   - Riêng biểu đồ trọng số từ khóa ([top_features_per_genre.png](../outputs/figures/top_features_per_genre.png)) sử dụng **`Logistic Regression`** vì `LinearSVC` được bọc qua `CalibratedClassifierCV(cv=3)` (3 fold hiệu chỉnh Platt không xuất một vector `coef_` đơn nhất để diễn giải trực tiếp).

---

## 3. Hạn chế của hệ thống hiện tại

Các phân tích định lượng từ EDA, kiểm tra chất lượng đầu vào và đánh giá trên `3.117` mẫu Test chỉ ra 6 hạn chế cụ thể sau:

1. **Mất cân bằng nhãn sâu và lệch nguồn thu thập dữ liệu:**
   - Số lượng mẫu chênh lệch hơn `135` lần giữa nhãn phổ biến nhất (`ngon_tinh = 9.649`) và nhãn hiếm nhất (`quan_truong = 71`). Nguồn `webtruyen.vn` chiếm tới **`89.19%`** tập dữ liệu sạch, khiến hiệu năng trên các nguồn bổ sung có văn phong khác biệt (`truyenfull.live n=70`, `metruyenchu.com.vn n=5`, `webnovel.vn n=4`) thấp hơn rõ rệt trong [error_analysis_by_slice.csv](../outputs/tables/error_analysis_by_slice.csv).
2. **Độ chồng lấn ngữ nghĩa cao và nhãn hình thức khó suy từ văn án:**
   - Trên `Linear SVM`, phần lớn cặp `False Positive` lớn nhất rơi vào các thẻ sắc thái thường đồng xuất hiện (`ngon_tinh -> nu_cuong = 475`, `ngon_tinh -> hai_huoc = 366`, `co_dai -> nu_cuong = 364`, `ngon_tinh -> nguoc = 337`, `ngon_tinh -> doan_van = 319`).
   - Một số nhãn mô tả **hình thức/độ dài tác phẩm** thay vì nội dung cốt truyện như `tieu_thuyet` (`F1 = 0.0840`, `n=116`) và `doan_van` (`F1 = 0.2234`, `n=165`), hoặc nhãn ít mẫu như `quan_truong` (`0.1818`, `n=11`), `gia_dau` (`0.2124`), `di_nang` (`0.2213`) rất khó tách biệt chỉ qua văn án giới thiệu. Ngoài ra, nhãn gốc trên web truyện đôi khi gắn thiếu dẫn tới trường hợp mô hình đoán hợp lý theo nội dung văn án nhưng vẫn bị tính là `False Positive`.
3. **Thiếu thông tin ở văn án ngắn và giới hạn biểu diễn túi từ (`TF-IDF`):**
   - Trong phân tích lát cắt, nhóm văn án ngắn **`<100 từ`** (`n=666`, trung bình `71.0` từ) chỉ đạt `Linear SVM Micro-F1 = 0.4921` (`MLP = 0.4642`), thấp hơn hơn `10` điểm % so với nhóm **`>250 từ`** (`n=808`, `SVM Micro-F1 = 0.5991`, `MLP = 0.5845`).
   - Biểu diễn `TF-IDF (1, 2)-gram` xử lý độc lập từng cụm 1–2 từ, chưa nắm bắt được quan hệ ngữ nghĩa tầm xa, ẩn dụ hoặc chuyển biến cốt truyện qua nhiều câu.
4. **Còn sót một phần nhỏ nhiễu từ dữ liệu web và từ dừng chưa phủ hết:**
   - Biểu đồ giải thích `coef_` phát hiện từ khóa nhiễu dạng tên tài khoản/converter là **`ngocquynh520`** lọt vào Top-8 của `ngon_tinh`, cùng các từ chức năng phổ thông chưa vào danh sách stopwords như **`cái`**, **`làm`** ở `lich_su`. Đồng thời vẫn còn **`7.52%`** (`1.564`) mẫu sót một số tag phụ ở phần mở đầu thiếu từ chốt `"Văn án:"`.
5. **Xu hướng dự đoán nhiều nhãn hơn thực tế để kéo `Recall` nhãn hiếm:**
   - Số nhãn thực tế trung bình trên tập Test là **`3.16`** nhãn/truyện, trong khi cả 4 mô hình dự đoán trung bình **`4.41`–`4.93`** nhãn/truyện (trên `MLP`, nhóm lỗi chỉ thừa nhãn `FP_only` chiếm **`31.6%`**, lỗi vừa thừa vừa thiếu `Both` chiếm **`47.9%`**) do mục tiêu tối ưu ngưỡng theo `Macro-F1` ưu tiên phủ các nhãn ít mẫu.
6. **Giới hạn của bộ trích xuất URL thuần HTTP trên ứng dụng:**
   - Module [src/crawl/url_fetcher.py](../src/crawl/url_fetcher.py) dùng `requests` kết hợp tách HTML tĩnh nên không thực thi JavaScript trên các trang SPA hiện đại và có thể bị chặn bởi tường lửa chống bot (`403` / `429`) ở một số website (khi gặp lỗi vẫn chuyển hướng an toàn về chế độ dán văn bản thủ công).

---

## 4. Hướng phát triển tiếp theo

1. **Làm sạch sâu hơn và tinh chỉnh hệ thống nhãn:**
   - Bổ sung quy tắc lọc tên tài khoản/nickname dạng chữ ghép số (`[a-z]+\d{2,}` như `ngocquynh520`), mở rộng bộ stopwords tiếng Việt (thêm các hư từ/động từ chung xuất hiện đều ở mọi thể loại như `cái`, `làm`, `việc`) và xử lý triệt để cụm tag phụ đầu văn bản.
   - Thu thập bổ sung mẫu cho nhóm nhãn hiếm (`quan_truong`, `tham_hiem`, `nu_phu`, `quan_su`, `kiem_hiep`) từ nhiều nguồn hơn, đồng thời cân nhắc tách nhóm thẻ hình thức (`doan_van`, `tieu_thuyet`) ra khỏi bài toán phân loại nội dung để tránh gây nhiễu cho mô hình.
2. **Kết hợp đa trường đầu vào có kiểm soát rò rỉ nhãn (`summary + title` và trích đoạn đầu truyện):**
   - Khảo sát sơ bộ trên tập `Validation` (`3.085` mẫu, `Logistic Regression C=5.0`) cho thấy khi ghép thêm **tựa đề truyện đã qua `remove_label_leakage()`** cùng văn án (`tokens`), hiệu năng tăng thực chất từ `Macro PR-AUC = 0.3777 -> 0.3965` (`+0.0188`), `Macro-F1 = 0.4235 -> 0.4337` (`+0.0102`) và `Micro-F1 = 0.5467 -> 0.5626` (`+0.0159`); đồng thời khẳng định cần giữ bước lọc rò rỉ vì `9.43%` (`1.962`) tựa đề gốc chứa thẳng từ khóa tên thể loại (đặc biệt ở `nu_phu` `47.6%`, `mat_the` `46.6%`).
   - Đối với phân khúc văn án quá ngắn (`<100 từ`), có thể thiết kế kiến trúc **hai nhánh đặc trưng có trọng số riêng** kết hợp thêm đoạn mở đầu Chương 1 để bù ngữ cảnh mà không làm loãng trọng số từ khóa của văn án chính.
3. **Thử nghiệm mô hình ngôn ngữ tiền huấn luyện tiếng Việt và khai thác tương quan nhãn:**
   - Khi có tài nguyên GPU, thử nghiệm fine-tune các mô hình Transformer tiếng Việt (`PhoBERT`, `ViDeBERTa`) kết hợp hàm mất mát chuyên trị mất cân bằng đa nhãn (`Asymmetric Loss`, `Focal Loss`) để nắm bắt ngữ nghĩa câu sâu hơn so với túi từ `TF-IDF`.
   - Khai thác tường minh cấu trúc đồng xuất hiện `35×35` thông qua *Classifier Chains* hoặc *Label Graph Attention* nhằm giảm mâu thuẫn cặp nhãn và kiểm soát số nhãn dự đoán thừa.
4. **Mở rộng tính năng sản phẩm trên ứng dụng Streamlit:**
   - Bổ sung chế độ tải lên tệp `.csv` / nhiều văn án để phân loại hàng loạt và xuất kết quả, lưu lịch sử kiểm tra, và tích hợp tùy chọn trình duyệt không giao diện (*headless browser*) cho các trang truyện render động bằng JavaScript.
