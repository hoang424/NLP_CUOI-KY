# Báo cáo Kết quả Phần 2: Tiền xử lý tiếng Việt & Trích xuất đặc trưng — _TV2 - Nguyễn Thùy Dương_

- **Phụ trách:** TV2 - Nguyễn Thùy Dương (`31241024100`)
- **Phạm vi mảng việc:** Tiếp nhận [stories.csv](../data/processed/stories.csv) từ TV1 $\rightarrow$ Làm sạch văn bản, xóa nhiễu ngoại lai & chống rò rỉ nhãn (`src/preprocessing/*`) $\rightarrow$ Lọc hậu xử lý (`MIN_CLEAN_TOKENS = 5`) & chia tập phân tầng đa nhãn ([stories_clean.csv](../data/processed/stories_clean.csv)) $\rightarrow$ Kiểm tra chất lượng đầu vào train (`tokens`) & 10 mẫu đối chiếu $\rightarrow$ Xây dựng module trích xuất đặc trưng (`src/features/*`) bàn giao cho TV3 & TV4.
- **Trạng thái:** **Đã hoàn thành đầy đủ trên `20.805` mẫu giữ lại sau lọc (`35` nhãn chuẩn), xuất [stories_clean.csv](../data/processed/stories_clean.csv) (`train = 14.603`, `val = 3.085`, `test = 3.117`) và hoàn tất kiểm tra chất lượng đầu vào `tokens`.**

---

## 1. Pipeline tiền xử lý tiếng Việt & Chống rò rỉ nhãn (`src/preprocessing/`)

Dựa trên các yêu cầu xử lý văn bản gốc mà TV1 đã chỉ ra trong [01_tv1_thu_thap_va_eda.md](01_tv1_thu_thap_va_eda.md), TV2 xây dựng chuỗi xử lý `preprocess_text()` gồm 3 tầng kế tiếp nhau kèm bước lọc hậu xử lý trước khi chia tập:

1. **Làm sạch cơ bản & xóa nhiễu ngoại lai ([clean.py](../src/preprocessing/clean.py)):**
   - `clean_text()` chuẩn hóa Unicode về dạng **`NFC`**, giải mã HTML entities (`html.unescape`), loại bỏ URL và thẻ HTML.
   - Loại bỏ triệt để cụm footer bản quyền tiếng Anh trên `webnovel.vn` bằng `COPYRIGHT_FOOTER_RE` (`© 20xx...`, `© Zhiyuan Yuedu...`, `© Douyin Vision...`, `Shanghai Xuanting`, `Vietnamese publication rights...`), xóa toàn bộ chữ Hán/CJK bằng `CJK_RE` (`[\u4e00-\u9fff\u3400-\u4dbf]`) và chuẩn hóa các chuỗi ký tự thoát `\r\n` bị mất dấu gạch chéo (`LITERAL_RN_VI_WORD_RE`, `LITERAL_RN_PUNCT_RE`, `LITERAL_RN_STANDALONE_RE`, `LITERAL_FULLRN_RE`).
   - Chạy `split_case_boundaries()` **trước** `.lower()` để tách các từ dính liền tại ranh giới chữ thường $\rightarrow$ chữ hoa, chữ viết tắt $\rightarrow$ chữ thường và **chữ số $\rightarrow$ chữ hoa** (ví dụ `tráiĐại` $\rightarrow$ `trái Đại`, `HEEditor` $\rightarrow$ `HE Editor`, `2003Hắn` $\rightarrow$ `2003 Hắn`), đồng thời giữ nguyên danh sách ngoại lệ `CAMELCASE_WHITELIST` (`WeChat`, `iPhone`, `YouTube`, `TikTok`...).
   - Chuyển về chữ thường, thay gạch dưới/ký tự đặc biệt bằng khoảng trắng và chuẩn hóa khoảng trắng thừa.
2. **Chống rò rỉ nhãn & lọc metadata ([leakage.py](../src/preprocessing/leakage.py)):**
   - `remove_label_leakage()` dùng `HEADER_GENRE_BLOCK_RE` để cắt cụm khai báo mở đầu dạng `"Thể loại: ... (Văn án|Giới thiệu|Tóm tắt|Nội dung):"`, `METADATA_VALUE_RE` để cắt các dòng giá trị metadata (`Tác giả:`, `Editor:`, `Beta:`, `Dịch giả:`, `Độ dài: ... chương`, `CP chính:`, `Tên gốc:`) kể cả khi thiếu chữ chốt `"Văn án:"`, và `LEADING_LABEL_PREFIX_RE` để xóa tiền tố `"Thể loại:"` / `"Văn án:"`.
   - Xóa các cụm từ khóa chuyên biệt trong `LEAKAGE_KEYWORDS` ([src/config.py](../src/config.py)) theo thứ tự từ dài đến ngắn để tránh sót mảnh từ, đồng thời giữ lại các từ/cụm phổ thông mang nghĩa tự nhiên trong câu văn (*sủng, ngược, khác, tâm linh, kinh doanh, phát triển bản thân*).
3. **Tách từ tiếng Việt, Lọc từ dừng & Lọc mẫu rỗng/siêu ngắn ([tokenizer.py](../src/preprocessing/tokenizer.py), [pipeline.py](../src/pipeline.py)):**
   - `tokenize_vietnamese()` tách từ ghép tiếng Việt bằng **`underthesea`** (có cơ chế chuyển đường dẫn 8.3 trên Windows cho `pycrfsuite`) và lọc **125 từ dừng** trong [vietnamese_stopwords.txt](../data/stopwords/vietnamese_stopwords.txt): cố ý **giữ lại `12` đại từ nhân xưng** mang tín hiệu thể loại (`anh, chị, em, ông, bà, hắn, nàng, chàng, y, ngài, tôi, ta`) và lọc thêm **`17` token metadata** đặc thù web truyện (`editor, beta, convert, converter, dịch_giả, tình_trạng, số_chương, độ_dài, wattpad, trans, translator, edit, raw, biên_tập, chuyển_ngữ, tên_gốc, bìa`).
   - Sau khi chạy `preprocess_text()`, `prepare_clean_dataset()` áp dụng ngưỡng **`MIN_CLEAN_TOKENS = 5`** ([src/config.py](../src/config.py)) để loại `10` mẫu chỉ toàn header/metadata (trống hoặc `< 5` token) trước khi chia tập `train / val / test`.

### Hiệu quả làm sạch đo trên `20.805` mẫu giữ lại (`summary` $\rightarrow$ `summary_clean` $\rightarrow$ `tokens`)

| Chỉ tiêu kiểm tra | Trước xử lý (`summary`) | Sau xử lý (`summary_clean` / `tokens`) | Mức giảm / Ghi nhận |
|---|---:|---:|---|
| Văn án chứa dấu tổ hợp `NFD` (chưa `NFC`) | 1.034 | **0** | Giảm **100%** |
| Truyện dính ranh giới hoa/thường & `số -> hoa` (ngoài whitelist) | 772 *(545 hoa/thường)* | **0** | Giảm **100%** |
| Văn án chứa ký tự chữ Hán (CJK) | 856 | **0** | Giảm **100%** |
| Truyện dính footer bản quyền tiếng Anh (`webnovel.vn`) | 125 | **0** | Giảm **100%** |
| Cụm header `"Thể loại: ... Văn án/Giới thiệu:"` | 2.958 | **0** | Giảm **100%** |
| Văn án chứa từ khóa rò rỉ `LEAKAGE_KEYWORDS` | 9.436 | **2** | Giảm **99.98%** |
| Độ dài trung vị / trung bình (`từ` $\rightarrow$ `token`) | `165.0` / `212.28` | **`88.0`** / **`111.30`** | Nén **`47.57%`** dung lượng (đã giữ 12 đại từ) |

---

## 2. Chia tập phân tầng đa nhãn & Phân bố 35 nhãn trên `stories_clean.csv`

Sau khi lọc `10` mẫu `< 5` token từ `20.815` mẫu đầu vào của [stories.csv](../data/processed/stories.csv), sử dụng `assign_splits()` ([src/pipeline.py](../src/pipeline.py)) với thuật toán **`IterativeStratification`** (`RANDOM_STATE = 42`) chia `20.805` mẫu theo tỷ lệ **`70% / 15% / 15%`** **trước** khi fit bất kỳ bộ vector hóa hoặc embedding nào nhằm tránh rò rỉ dữ liệu:
- **`train`:** **`14.603`** mẫu (`70.19%`) | **`val`:** **`3.085`** mẫu (`14.83%`) | **`test`:** **`3.117`** mẫu (`14.98%`).
- Kết quả được lưu tại [stories_clean.csv](../data/processed/stories_clean.csv) (`20.805` dòng × `52` cột, bổ sung `summary_clean`, `tokens`, `split`; `0` ô rỗng ở `summary_clean`, `tokens`, `split`). Toàn bộ 35 nhãn đều có mặt đầy đủ ở cả `val` và `test` với tối thiểu `9` mẫu (`tham_hiem`: `9`, `quan_truong`: `10`/`11`).

| Nhãn chuẩn | `train` (`14.603`) | `val` (`3.085`) | `test` (`3.117`) | Tổng (`20.805`) | Nhãn chuẩn | `train` (`14.603`) | `val` (`3.085`) | `test` (`3.117`) | Tổng (`20.805`) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `ngon_tinh` | 6.234 | 1.704 | 1.704 | 9.642 | `linh_di` | 531 | 113 | 114 | 758 |
| `hien_dai` | 4.367 | 935 | 936 | 6.238 | `di_nang` | 440 | 94 | 94 | 628 |
| `co_dai` | 4.241 | 908 | 909 | 6.058 | `tong_tai` | 386 | 104 | 98 | 588 |
| `sung` | 3.250 | 777 | 778 | 4.805 | `tieu_thuyet` | 345 | 123 | 116 | 584 |
| `dam_my` | 2.790 | 598 | 598 | 3.986 | `khoa_huyen` | 373 | 72 | 73 | 518 |
| `nu_cuong` | 2.690 | 537 | 537 | 3.764 | `hoc_duong` | 411 | 49 | 49 | 509 |
| `xuyen_khong` | 2.071 | 443 | 444 | 2.958 | `vong_du` | 381 | 52 | 53 | 486 |
| `khac` | 2.054 | 440 | 441 | 2.935 | `lich_su` | 364 | 56 | 56 | 476 |
| `trong_sinh` | 1.705 | 365 | 366 | 2.436 | `bach_hop` | 335 | 67 | 68 | 470 |
| `huyen_huyen` | 1.698 | 364 | 364 | 2.426 | `trinh_tham` | 318 | 68 | 69 | 455 |
| `hai_huoc` | 1.520 | 325 | 326 | 2.171 | `di_gioi` | 297 | 64 | 64 | 425 |
| `nguoc` | 1.021 | 345 | 345 | 1.711 | `kiem_hiep` | 289 | 62 | 62 | 413 |
| `tien_hiep` | 986 | 211 | 212 | 1.409 | `mat_the` | 306 | 53 | 53 | 412 |
| `cung_dau` | 894 | 187 | 196 | 1.277 | `nu_phu` | 332 | 20 | 30 | 382 |
| `dien_van` | 848 | 180 | 184 | 1.212 | `quan_su` | 172 | 37 | 37 | 246 |
| `he_thong` | 755 | 162 | 162 | 1.079 | `tham_hiem` | 216 | 9 | 9 | 234 |
| `doan_van` | 690 | 201 | 165 | 1.056 | `quan_truong` | 50 | 10 | 11 | 71 |
| `gia_dau` | 614 | 110 | 113 | 837 | — | — | — | — | — |

---

## 3. Kiểm tra chất lượng đầu vào huấn luyện sau tiền xử lý (`tokens` trên `stories_clean.csv`)

### 3.1. Cách suy luận kiểm tra đầu vào sau tiền xử lý
Cột `tokens` là đầu vào trực tiếp để đi vào `TfidfVectorizer` dùng chung cho toàn bộ mô hình ML và Deep Learning (`MLP`). Vì vậy, TV2 kiểm định trực tiếp trên `20.805` dòng của cột `tokens` theo 4 nhóm tiêu chí sau:
1. **Nhiễu ngoại lai & metadata web truyện (`tok_cjk`, `tok_copyright_en`, `tok_metadata`, `tok_rn`):** Kiểm tra xem chữ Hán CJK, footer bản quyền tiếng Anh ở `webnovel.vn`, 17 token metadata (`editor`, `beta`, `dịch_giả`, `độ_dài`...) và chuỗi thoát `rn` còn lọt vào `tokens` hay đã về `0.00%`.
2. **Rò rỉ tag phụ & từ khóa sót (`tok_subtag_leak`, `tok_residual_leak`):** Theo dõi tần suất cụm từ mô tả motif nội dung (`chủ_công`, `tu_tiên`, `1x1`) hoặc từ khóa hiếm nằm trong `LEAKAGE_KEYWORDS` còn xuất hiện trong ngữ cảnh tự nhiên.
3. **Đặc trưng số & từ đơn (`tok_digits`, `tok_single_char`, `tok_digit_alpha_glue`):** Ghi nhận tỷ lệ văn án còn chữ số, token 1 ký tự (tăng nhẹ từ `22.83%` lên `24.19%` do chủ đích giữ lại đại từ `y`) và các ký hiệu ghép số–chữ mang nghĩa (`1x1`, `1v1`, `3s`).
4. **Biên độ dài đầu vào (`tok_empty`, `tok_lt5`, `tok_lt15`, `tok_gt750`):** Bảo đảm **`0.00% (0)`** mẫu rỗng hoặc `< 5` token sau ngưỡng lọc `MIN_CLEAN_TOKENS = 5`, đồng thời xác nhận số mẫu vượt ngưỡng `750` token chỉ còn `0.10%` (`p99.9 = 734.7`).

### 3.2. Bảng tỷ lệ `%` tình trạng trên `tokens` theo từng nguồn (`20.805` mẫu)

| Tình trạng kiểm tra trong `tokens` | `wetruyen.com` | `truyenfull.live` | `metruyenchu.com.vn` | `webnovel.vn` | **TOÀN TẬP** |
|---|---:|---:|---:|---:|---:|
| Còn chữ số | 28.91% (5.364) | 38.97% (661) | 46.65% (195) | 27.41% (37) | **30.07% (6.257)** |
| Còn token 1 ký tự (`a-z`, `đ`, có giữ đại từ `y`) | 25.35% (4.704) | 13.68% (232) | 21.53% (90) | 5.19% (7) | **24.19% (5.033)** |
| Còn tag phụ mô tả nội dung (`chủ_công`, `tu_tiên`, `1x1`...) | 7.78% (1.443) | 3.60% (61) | 11.24% (47) | 9.63% (13) | **7.52% (1.564)** |
| Còn ký hiệu số–chữ (`1x1`, `1v1`, `3s`...) | 0.72% (134) | 0.83% (14) | 0.24% (1) | 0.00% (0) | **0.72% (149)** |
| Ngắn (`5–14` token, `< 15` token) | 0.98% (182) | 1.00% (17) | 0.96% (4) | 0.00% (0) | **0.98% (203)** |
| Còn sót `LEAKAGE_KEYWORDS` trong cụm ghép | 0.32% (60) | 0.53% (9) | 0.48% (2) | 0.74% (1) | **0.35% (72)** |
| Còn từ metadata chung (`nguồn`, `tác_giả`, `cv`...; riêng 17 từ stopwords = `0.00%`) | 0.20% (38) | 0.18% (3) | 0.00% (0) | 0.00% (0) | **0.20% (41)** |
| Văn án rất dài (`> 750` token) | 0.11% (20) | 0.06% (1) | 0.00% (0) | 0.00% (0) | **0.10% (21)** |
| Còn đoạn tiếng Anh (`>= 3` từ, không còn footer bản quyền) | 0.02% (3) | 0.00% (0) | 0.24% (1) | **0.00% (0)** | **0.02% (4)** |
| Còn ký tự chữ Hán (CJK) | 0.00% (0) | 0.00% (0) | 0.00% (0) | 0.00% (0) | **0.00% (0)** |
| Còn lỗi chuỗi thoát `rn` / `rnrn` | 0.00% (0) | 0.00% (0) | 0.00% (0) | 0.00% (0) | **0.00% (0)** |
| Rỗng (`0` token) hoặc Siêu ngắn (`< 5` token) | 0.00% (0) | 0.00% (0) | 0.00% (0) | 0.00% (0) | **0.00% (0)** |
| **Tổng hợp: mẫu còn $\ge$ 1 điểm lưu ý chính** | **8.26% (1.533)** | **4.30% (73)** | **11.96% (50)** | **9.63% (13)** | **8.02% (1.669)** |

### 3.3. Tổng kết từ kiểm tra 10 mẫu đối chiếu
1. **Loại sạch các nguồn nhiễu phi văn học:** Footer bản quyền tiếng Anh trên `webnovel.vn` giảm từ `92.59%` xuống **`0.00%`** (`ST_0561` chuyển Top TF-IDF sang `sâu_sắc`, `hấp_dẫn`, `tu_tiên`), chữ Hán CJK giảm từ `4.11%` xuống **`0.00%`** (`ST_2084` không còn `他笑时风华正茂`), chuỗi thoát `\r\n` mất dấu gạch chéo ở `ST_0151` không còn tạo token `rn` hay `Truyệnrn`.
2. **Bảo đảm 100% mẫu đầu vào đạt độ dài tối thiểu:** `10` mẫu chỉ có header/metadata và `< 5` token sau tiền xử lý (như `ST_9127` *Thay Thế*) đã bị loại khỏi `stories_clean.csv`; toàn tập có **`0`** mẫu rỗng.
3. **Làm sạch metadata không phụ thuộc `"Văn án:"` & giữ tín hiệu ngôn ngữ:** `METADATA_VALUE_RE` và 17 stopwords metadata đưa toàn bộ từ khóa `editor`, `beta`, `dịch_giả`, `độ_dài` về **`0.00%`** (`ST_0827` loại sạch `edit`, `bìa`, còn `ST_0007` giữ đúng cụm *"phát triển bản thân"*), đồng thời **`12` đại từ nhân xưng** (`hắn`, `nàng`, `ta`, `anh`, `em`...) được giữ nguyên làm tín hiệu phân biệt `co_dai`, `tien_hiep`, `dam_my`, `hien_dai` (`ST_1344`, `ST_2084`).

### 3.4. Code Python truy xuất kiểm tra đầu vào `tokens` (`stories_clean.csv`)

```python
import re, unicodedata
import pandas as pd
from src.config import LEAKAGE_KEYWORDS, MIN_CLEAN_TOKENS, STORIES_CLEAN_CSV

df = pd.read_csv(STORIES_CLEAN_CSV, encoding="utf-8")
leak_kws = sorted({unicodedata.normalize("NFC", k.strip().lower()) for k in LEAKAGE_KEYWORDS if k.strip()}, key=len, reverse=True)
leak_re = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(k) for k in leak_kws) + r")(?!\w)", re.IGNORECASE | re.UNICODE)

s_tok = df["tokens"].fillna("").astype(str)
df["tok_len"] = s_tok.str.split().str.len()
df["tok_metadata"] = s_tok.str.contains(r"\b(?:editor|beta|convert|converter|nguồn|tác_giả|tình_trạng|số_chương|độ_dài|dịch_giả|trans|translator|edit|cv|wattpad|raw|biên_tập|chuyển_ngữ|tên_gốc)\b", regex=True)
df["tok_subtag_leak"] = s_tok.str.contains(r"\b(?:chủ_công|chủ_thụ|tu_tiên|ngọt_sủng|song_khiết|cường_cường|thanh_mai|trúc_mã|1x1|nhất_công|nhất_thụ)\b", regex=True)
df["tok_cjk"] = s_tok.str.contains(r"[\u4e00-\u9fff\u3400-\u4dbf]", regex=True)
df["tok_rn"] = s_tok.str.contains(r"(?:^| )rn(?: |$)|rnrn", regex=True)
df["tok_english_heavy"] = s_tok.apply(lambda t: len(re.findall(r"\b(?:the|and|rights|reserved|all|with|company|limited|ltd|of|by|copyright|literature|publication|entertainment|communication)\b", t)) >= 3)
df["tok_residual_leak"] = s_tok.apply(lambda t: bool(leak_re.search(t.replace("_", " "))))
df["tok_lt5"] = df["tok_len"] < MIN_CLEAN_TOKENS

for src in ["wetruyen.com", "truyenfull.live", "metruyenchu.com.vn", "webnovel.vn"]:
    sub = df[df["source"] == src]
    print(f"{src:20s} | meta={sub['tok_metadata'].mean()*100:5.2f}% | cjk={sub['tok_cjk'].mean()*100:5.2f}% | rn={sub['tok_rn'].mean()*100:5.2f}% | en={sub['tok_english_heavy'].mean()*100:5.2f}% | lt5={int(sub['tok_lt5'].sum())}")
```

---

## 4. Trích xuất đặc trưng dùng chung (`src/features/`) & Kiểm thử

- **TF-IDF ([bow_tfidf.py](../src/features/bow_tfidf.py)):** Cung cấp `fit_transform_tfidf()` (`ngram_range=(1, 2)`, `max_features=10000`, `sublinear_tf=True`) — **chỉ fit trên tập `train` (`14.603` mẫu)**, thu được ma trận `X_train` kích thước `(14603, 10000)` (`1.248.677` phần tử khác 0, mật độ `0.8551%`), sau đó transform `val` (`3.085`) và `test` (`3.117`), lưu ra [tfidf_vectorizer.pkl](../models/tfidf_vectorizer.pkl) làm đầu vào chung duy nhất cho cả TV3 và TV4.
- **Unit tests ([tests/test_preprocessing.py](../tests/test_preprocessing.py)):** **13/13 PASS** (kiểm tra chuẩn hóa `NFC`, tách ranh giới hoa/thường & `chữ số -> chữ hoa`, bảo toàn `CAMELCASE_WHITELIST`, xóa HTML/URL/CJK/footer bản quyền/`rn`, cắt header thể loại & `METADATA_VALUE_RE`, xóa `LEAKAGE_KEYWORDS`, giữ lại 12 đại từ nhân xưng và lọc 125 stopwords).
