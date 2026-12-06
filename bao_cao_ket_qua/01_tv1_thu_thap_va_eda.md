# Báo cáo Kết quả Phần 1: Thu thập dữ liệu, Chuẩn hóa 35 nhãn & EDA — _TV1_

- **Phụ trách:** Thành viên 1 (`feat/crawl-eda`)
- **Phạm vi mảng việc:** Thu thập đa nguồn (`src/crawl/*`) $\rightarrow$ Khử trùng & chuẩn hóa 35 nhãn (`data/processed/stories.csv`) $\rightarrow$ Phân tích khám phá đa nhãn (EDA) & Kiểm tra chất lượng dữ liệu gốc (`summary`) để bàn giao cho TV2.
- **Trạng thái:** **Hoàn thành đầy đủ trên `21.527` bản ghi thô đa nguồn $\rightarrow$ `20.815` truyện hợp lệ (`35` nhãn chuẩn) trong [stories.csv](../data/processed/stories.csv) và [01_eda.ipynb](../notebooks/01_eda.ipynb).**

---

## 1. Thu thập đa nguồn & Hợp nhất liên nguồn (`src/crawl/`)

### 1.1. Nguồn dữ liệu nền tảng và nhu cầu bổ sung mẫu
Nguồn dữ liệu chính được thu thập từ **`webtruyen.vn`** (chuyển hướng chính thức về `wetruyen.com`) qua toàn bộ **42 chuyên mục thể loại** (`2.269` trang). Hàm `crawl_webtruyen()` dùng `records_by_url` để gộp trực tiếp thẻ `genres_raw` và `category_crawled` cho từng URL duy nhất, thu về **`18.739` bản ghi thô duy nhất theo URL** (sau khử trùng tên truyện/văn án nội bộ còn **`18.617` truyện duy nhất**, trong đó `18.613` truyện hợp lệ theo hệ 35 nhãn).

Trên tập nền tảng này, nhiều thể loại chuyên biệt có số lượng mẫu còn ít (*Thám Hiểm* `18`, *Quan Trường* `36`, *Quân Sự* `90`, *Nữ Phụ* `119`, *Lịch Sử / Dã Sử* `143`, *Võng Du* `149`, *Học đường / Truyện teen* `180`, *Khoa Huyễn* `203`, *Mạt Thế* `204`, *Trinh Thám* `233`). Nhóm tiến hành khảo sát và thu thập bổ sung từ 3 trang truyện tiếng Việt công khai tuân thủ `robots.txt` để gia tăng độ phủ cho 10 thể loại thiếu mẫu.

### 1.2. Thu thập từ các nguồn bổ sung
- **`truyenfull.live` (Nguồn bổ sung chính):** Dùng chung hệ thẻ thể loại đa nhãn với `webtruyen.vn` và cung cấp mô tả định nghĩa chuyên mục (`div.cat-desc`). Hàm `crawl_truyenfull()` thu thập có kiểm soát **10 chuyên mục thiếu mẫu** (cào toàn bộ *Thám Hiểm* `9` trang, *Quan Trường* `3` trang, *Quân Sự* `8` trang, *Lịch Sử* `10` trang, *Võng Du* `13` trang; giới hạn trang với *Nữ Phụ*, *Truyện Teen*, *Khoa Huyễn*, *Mạt Thế*, *Trinh Thám*) và gộp thẻ theo URL duy nhất, thu được **`2.121` bản ghi thô** (`2.116` truyện duy nhất nội bộ) tại [truyenfull_raw.csv](../data/raw/truyenfull_raw.csv).
- **`metruyenchu.com.vn`:** Hàm `crawl_metruyenchu()` thu thập và lọc bỏ các trang chỉ chứa văn bản SEO mặc định (không có văn án thật), thu được **`420` truyện có văn án đầy đủ** (nổi bật với `145` truyện thuộc nhóm *Dã Sử* và các nhãn hiếm) lưu tại [metruyenchu_raw.csv](../data/raw/metruyenchu_raw.csv).
- **`webnovel.vn`:** Thu thập qua `sitemap.xml` và các trang `/all/` được **`247` bản ghi** ([webnovel_raw.csv](../data/raw/webnovel_raw.csv)). Bước chuẩn hóa nhãn tự động loại bỏ các đầu sách phi hư cấu (*Phát triển bản thân*, *Tâm linh*, *Kinh doanh*), giữ lại **`137` truyện mạng** có nhãn hợp lệ.
- **Các nguồn đã khảo sát nhưng loại bỏ:** `truyenhoan.com` (trùng hoàn toàn dữ liệu và ID với `wetruyen.com`), `truyenfull.vision` / `.bio` / `.vn` (lỗi HTTP 521) và một số trang chặn Cloudflare.

### 1.3. Khử trùng liên nguồn & Tạo `stories.csv` (`src/crawl/merge_data.py`)

Hàm `merge_raw_and_labeled()` đọc 4 tệp thô trong `ACTIVE_RAW_CSVS`, chạy `deduplicate_stories()` (chuẩn hóa `title` và `summary`, giữ văn án dài hơn, gộp toàn bộ thẻ `genres_raw` phân cách bằng `|`) rồi chuẩn hóa nhãn:
- Từ **`21.527` bản ghi thô** $\rightarrow$ **`20.926` truyện duy nhất** (loại `601` bản ghi trùng giữa các nguồn hoặc đăng lại khác URL).
- Áp dụng bộ `35` nhãn chuẩn (`normalize_genres()`) và lọc các đầu sách phi hư cấu / chỉ có nhãn địa lý (`111` bản ghi) $\rightarrow$ xuất **`20.815` truyện hợp lệ** vào [stories.csv](../data/processed/stories.csv) (`49` cột).

| Nguồn dữ liệu | Bản ghi thô (duy nhất URL) | Truyện duy nhất nội bộ | Hợp lệ theo 35 nhãn | Giữ lại sau khử trùng liên nguồn | Tỷ lệ đóng góp |
|---|---:|---:|---:|---:|---:|
| `webtruyen.vn` (`wetruyen.com`) | 18.739 | 18.617 | 18.613 | **18.566** | 89.20% |
| `truyenfull.live` | 2.121 | 2.116 | 2.116 | **1.696** | 8.15% |
| `metruyenchu.com.vn` | 420 | 420 | 420 | **418** | 2.01% |
| `webnovel.vn` | 247 | 245 | 137 | **135** | 0.65% |
| **Tổng cộng (`4` nguồn)** | **21.527** | — | — | **20.815** | **100.00%** |

Bảng đối chiếu số lượng mẫu ở 10 thể loại thiếu dữ liệu trước và sau khi mở rộng nguồn:

| Thể loại được bổ sung | Tập nền (`webtruyen.vn`) | Sau khi gộp 4 nguồn | Mức tăng |
|---|---:|---:|---|
| `tham_hiem` (Thám hiểm) | 18 | **234** | +216 (**×13.0**) |
| `quan_truong` (Quan trường) | 36 | **71** | +35 (**×2.0**) |
| `quan_su` (Quân sự) | 90 | **246** | +156 (**×2.7**) |
| `nu_phu` (Nữ phụ) | 119 | **382** | +263 (**×3.2**) |
| `lich_su` (Lịch sử / Dã sử) | 143 | **476** | +333 (**×3.3**) |
| `vong_du` (Võng du / Game) | 149 | **486** | +337 (**×3.3**) |
| `hoc_duong` (Học đường / Truyện teen) | 180 | **510** | +330 (**×2.8**) |
| `khoa_huyen` (Khoa huyễn) | 203 | **518** | +315 (**×2.6**) |
| `mat_the` (Mạt thế) | 204 | **413** | +209 (**×2.0**) |
| `trinh_tham` (Trinh thám) | 233 | **455** | +222 (**×2.0**) |

---

## 2. Bảng 42 thẻ thể loại gốc & Cơ sở chuẩn hóa thành 35 nhãn

### 2.1. Định nghĩa và thống kê toàn bộ 42 thẻ trên `webtruyen.vn`

> **Lưu ý về nguồn định nghĩa:** Trang chuyên mục `wetruyen.com` không đăng mô tả thể loại mà chỉ sinh thẻ meta SEO theo mẫu chung (`"Danh sách 50 Truyện <Tên> full hay nhất..."`). Do đó, bảng dưới đây tham chiếu trực tiếp mô tả từ thẻ `<div class="cat-desc">` của nguồn đồng hệ nhãn **`truyenfull.live`** (`38/42` thẻ) kết hợp định nghĩa chuẩn tiểu thuyết mạng cho `4` thẻ còn lại (*Hiện Đại*, *Tổng tài*, *Tiểu Thuyết*, *Dã Sử*).

| STT | Thẻ gốc (`genres_raw`) | Định nghĩa thể loại | Số truyện (`webtruyen.vn`) | Quy tắc xử lý | Nhãn chuẩn (`35` nhãn) |
|---|---|---|---:|---|---|
| 1 | `Ngôn Tình` | Truyện thuộc kiểu lãng mạn, kể về những sự kiện vui buồn trong tình yêu nam–nữ của nhân vật chính | 8.557 | Giữ nguyên | `ngon_tinh` |
| 2 | `Cổ Đại` | Truyện có nội dung, bối cảnh và xã hội xảy ra ở thời cổ đại phong kiến | 5.788 | Giữ nguyên | `co_dai` |
| 3 | `Sủng` | Ngược với truyện ngược, đem lại cảm giác ngọt ngào vui vẻ khi nhân vật chính được nửa kia quan tâm, cưng chiều hết mình | 4.568 | Giữ nguyên | `sung` |
| 4 | `Đam Mỹ` | Truyện tình cảm lãng mạn giữa nhân vật nam và nam | 3.921 | Giữ nguyên | `dam_my` |
| 5 | `Đô Thị` | Những truyện có nội dung chủ yếu diễn ra trong môi trường đô thị hiện đại (cuộc sống thành thị, công sở, thương trường) | 3.771 | Gộp (`Đô Thị + Hiện Đại`) | `hien_dai` |
| 6 | `Nữ Cường` | Truyện có nhân vật nữ sở hữu tính cách, bản lĩnh, trí tuệ và thực lực mạnh mẽ, độc lập | 3.523 | Giữ nguyên | `nu_cuong` |
| 7 | `Hiện Đại` | Truyện lấy bối cảnh xã hội, văn hóa, công nghệ và lối sống thời kỳ hiện đại | 2.458 | Gộp (`Đô Thị + Hiện Đại`) | `hien_dai` |
| 8 | `Xuyên Không` | Nhân vật chính vì lý do nào đó mà bị đưa đến sinh sống ở một không gian hay một khoảng thời gian khác | 2.213 | Gộp (`Xuyên Không + Xuyên Nhanh`) | `xuyen_khong` |
| 9 | `Khác` | Những truyện có chủ đề pha trộn hoặc không thuộc riêng biệt các nhóm chuyên mục hẹp có sẵn trên web | 2.144 | Giữ nguyên | `khac` |
| 10 | `Trọng Sinh` | Nhân vật chính sau khi chết đi được quay trở lại quá khứ hoặc sống lại bằng chính kiếp trước để làm lại cuộc đời | 2.134 | Giữ nguyên | `trong_sinh` |
| 11 | `Hài Hước` | Những bộ truyện có nội dung, lời thoại và tình huống hài hước, đem lại tiếng cười vui vẻ cho độc giả | 1.979 | Giữ nguyên | `hai_huoc` |
| 12 | `Huyền Huyễn` | Truyện có các yếu tố huyền bí, pháp thuật, siêu nhiên, thế giới tưởng tượng mà khoa học khó giải thích | 1.733 | Giữ nguyên | `huyen_huyen` |
| 13 | `Ngược` | Truyện có tình tiết bi thương khiến người đọc xúc động mạnh, thường là nhân vật bị tổn thương thể xác hoặc tinh thần | 1.667 | Giữ nguyên | `nguoc` |
| 14 | `Cung Đấu` | Thể loại có các nhân vật trong hoàng cung thời phong kiến đấu đá, tranh sủng, âm mưu tính toán lẫn nhau | 1.227 | Giữ nguyên | `cung_dau` |
| 15 | `Tiên Hiệp` | Truyện kể về quá trình tu luyện (Luyện Khí, Trúc Cơ, Kim Đan, Nguyên Anh...) và khám phá thế giới tu chân thành tiên | 1.217 | Giữ nguyên | `tien_hiep` |
| 16 | `Điền Văn` | Thể loại nhẹ nhàng, kể về cuộc sống điền viên, canh nông, chăm sóc gia đình, buôn bán nhỏ và sự nghiệp bình dị | 1.069 | Giữ nguyên | `dien_van` |
| 17 | `Đoản Văn` | Những truyện có dung lượng ngắn gọn, cô đọng, thường chỉ kéo dài từ một đến vài chương | 983 | Giữ nguyên | `doan_van` |
| 18 | `Gia Đấu` | Còn gọi là trạch đấu; các tình tiết đấu đá, mưu tính giữa các thành viên trong gia đình hoặc dòng họ thế gia | 802 | Giữ nguyên | `gia_dau` |
| 19 | `Hệ Thống` | Nhân vật chính mang trong người một "hệ thống" cộng sinh, hoàn thành nhiệm vụ/yêu cầu để nhận phần thưởng hoặc năng lực | 789 | Giữ nguyên | `he_thong` |
| 20 | `Linh Dị` | Truyện có yếu tố ma quỷ, tâm linh, hiện tượng siêu nhiên rùng rợn, kinh dị | 619 | Giữ nguyên | `linh_di` |
| 21 | `Tổng tài` | Tiểu thuyết ngôn tình lấy nhân vật nam chính là chủ tịch, giám đốc điều hành tập đoàn quyền lực, giàu có (bá đạo tổng tài) | 586 | Giữ nguyên | `tong_tai` |
| 22 | `Tiểu Thuyết` | Các tác phẩm văn xuôi tự sự dài hơi có cốt truyện hoàn chỉnh, thiên về tâm lý – xã hội hoặc văn học đại chúng | 584 | Giữ nguyên | `tieu_thuyet` |
| 23 | `Dị Năng` | Nhân vật sở hữu các năng lực siêu nhiên đặc biệt (điều khiển nguyên tố, ngoại cảm, không gian...) mà người thường không có | 435 | Giữ nguyên | `di_nang` |
| 24 | `Bách Hợp` | Truyện tình cảm lãng mạn giữa nhân vật nữ và nữ | 416 | Giữ nguyên | `bach_hop` |
| 25 | `Kiếm Hiệp` | Truyện xoay quanh nhân vật chính rèn luyện bí kíp võ công, phiêu lưu hành hiệp trong giới võ lâm giang hồ | 320 | Giữ nguyên | `kiem_hiep` |
| 26 | `Dị Giới` | Trong truyện xuất hiện những thế giới khác biệt hoàn toàn với Trái Đất (luật lệ, chủng tộc, ma pháp hoặc nền văn minh riêng) | 259 | Giữ nguyên | `di_gioi` |
| 27 | `Trinh Thám` | Truyện mang yếu tố điều tra, suy luận logic, phá án hình sự ly kỳ và hấp dẫn | 233 | Giữ nguyên | `trinh_tham` |
| 28 | `Mạt Thế` | Truyện lấy bối cảnh ngày tận thế, thế giới sụp đổ vì thảm họa, thiên tai hoặc đại dịch (zombie/tang thi, sinh tồn) | 204 | Giữ nguyên | `mat_the` |
| 29 | `Khoa Huyễn` | Những bộ truyện giả tưởng có yếu tố khoa học công nghệ tiên tiến, vũ trụ, tinh tế, cơ giáp, AI | 203 | Giữ nguyên | `khoa_huyen` |
| 30 | `Truyện Teen` | Truyện viết cho lứa tuổi thanh thiếu niên, thường kể về tình cảm, tình bạn tuổi học đường hồn nhiên, trong sáng | 180 | Đổi tên hiển thị | `hoc_duong` (*Học đường / Truyện teen*) |
| 31 | `Xuyên Nhanh` | Còn gọi là mau xuyên / khoái xuyên; xuyên qua nhiều thế giới liên tiếp nhau để thực hiện nhiệm vụ | 153 | Gộp (`Xuyên Không + Xuyên Nhanh`) | `xuyen_khong` |
| 32 | `Võng Du` | Thể loại khoa học viễn tưởng lấy bối cảnh game online, thực tế ảo, tổ đội phó bản và thế giới trò chơi trực tuyến | 149 | Giữ nguyên | `vong_du` |
| 33 | `Lịch Sử` | Nội dung xảy ra trong bối cảnh lịch sử có thật hoặc gần sát với dòng chảy lịch sử thế giới thực | 134 | Gộp (`Lịch Sử + Dã Sử`) | `lich_su` |
| 34 | `Nữ Phụ` | Nhân vật chính xuyên vào hoặc thức tỉnh với thân phận nữ phụ (thường là pháo hôi/phản diện trong nguyên tác) để đổi vận | 119 | Giữ nguyên | `nu_phu` |
| 35 | `Quân Sự` | Truyện có yếu tố quân sự, binh pháp, chiến tranh, môi trường quân đội và người lính | 90 | Giữ nguyên | `quan_su` |
| 36 | `Đông Phương` | Thẻ chỉ bối cảnh địa lý – văn hóa thuộc các nước phương Đông | 55 | Loại bỏ (`NON_GENRE_TAGS`) | — |
| 37 | `Phương Tây` | Thẻ chỉ xuất xứ tác phẩm do các tác giả phương Tây sáng tác hoặc thuộc văn hóa phương Tây | 54 | Loại bỏ (`NON_GENRE_TAGS`) | — |
| 38 | `Quan Trường` | Truyện kể về quá trình đấu trí chính trị, điều hành bộ máy và thăng quan tiến chức trong chính trường | 36 | Giữ nguyên | `quan_truong` |
| 39 | `Thám Hiểm` | Nội dung truyện kể về các cuộc phiêu lưu thám hiểm địa danh kỳ bí, di tích cổ, vùng đất hiểm trở | 18 | Giữ nguyên | `tham_hiem` |
| 40 | `Dã Sử` | Truyện phỏng theo giai thoại, truyền thuyết lịch sử dân gian không ghi chính thức trong chính sử | 9 | Gộp (`Lịch Sử + Dã Sử`) | `lich_su` |
| 41 | `Việt Nam` | Thẻ phân loại tác phẩm thuộc nền văn học Việt Nam / tác giả Việt Nam | 5 | Loại bỏ (`NON_GENRE_TAGS`) | — |
| 42 | `Light Novel` | Dạng tiểu thuyết nhẹ có xuất xứ từ Nhật Bản hướng tới độc giả trẻ (chỉ xuất xứ văn hóa – xuất bản Nhật Bản) | 4 | Loại bỏ (`NON_GENRE_TAGS`) | — |

### 2.2. Cơ sở logic xây dựng hệ thống 35 nhãn chuẩn

Việc chuẩn hóa từ 42 thẻ gốc về 35 nhãn dựa trên sự đồng nhất về ngữ nghĩa thể loại, tránh gộp cơ học chỉ vì chênh lệch số lượng mẫu.

#### 2.2.1. Các cặp thẻ đồng trục ngữ nghĩa được hợp nhất (3 cặp)
1. **`Đô Thị + Hiện Đại` $\rightarrow$ `hien_dai` (*Hiện đại / Đô thị*):** Hai thẻ cùng mô tả bối cảnh xã hội hiện đại (đối lập trực tiếp với `co_dai`); `Đô Thị` nhấn mạnh không gian thành thị trong bối cảnh đương đại. Trên dữ liệu `webtruyen.vn`, có `749` truyện gắn đồng thời cả hai thẻ (`30,5%` truyện *Hiện Đại* đồng xuất hiện với *Đô Thị*, hệ số Jaccard đạt `13,7%`).
2. **`Xuyên Không + Xuyên Nhanh` $\rightarrow$ `xuyen_khong` (*Xuyên không / Xuyên nhanh*):** Mang quan hệ bao hàm (thể loại cha – nhánh biến thể), trong đó *Xuyên Nhanh* (mau xuyên) là mô-típ *Xuyên Không* lặp lại qua nhiều thế giới liên tiếp. Trên `webtruyen.vn`, `43,8%` truyện *Xuyên Nhanh* được gắn đồng thời thẻ *Xuyên Không*.
3. **`Lịch Sử + Dã Sử` $\rightarrow$ `lich_su` (*Lịch sử / Dã sử*):** Cùng khai thác bối cảnh lịch sử, triều đại và biến cố quá khứ. Ở cấp độ tóm tắt văn án, ranh giới giữa chính sử và dã sử/giai thoại khó tách biệt rành mạch; đồng thời *Dã Sử* trên `webtruyen.vn` chỉ có `9` mẫu nhưng được bổ sung mạnh từ `metruyenchu.com.vn` (`145` mẫu), tạo thành cụm *Lịch sử / Dã sử* với `476` mẫu.

#### 2.2.2. Phân định ranh giới giữa các nhóm thể loại lân cận (32 nhãn duy trì riêng)
- **Nhóm `Học đường / Truyện teen` (`hoc_duong`) vs `Hiện đại / Đô thị` (`hien_dai`):** Dù bối cảnh diễn ra ở thời hiện đại, *Truyện Teen* tập trung vào lứa tuổi học trò, môi trường trường lớp và tình cảm thanh xuân. Trên `webtruyen.vn`, Jaccard giữa *Truyện Teen* và *Hiện Đại* chỉ là **`0,3%`** (chỉ `4,4%` đồng xuất hiện), do đó được giữ làm một nhãn riêng với tên gọi *Học đường / Truyện teen*.
- **Nhóm `Dị năng` (`di_nang`), `Mạt thế` (`mat_the`) và `Khoa huyễn` (`khoa_huyen`):** Ba thể loại khác biệt rõ về trục nội dung và trường từ vựng (Jaccard giữa *Dị Năng*–*Khoa Huyễn* là **`3,7%`**, giữa *Mạt Thế*–*Khoa Huyễn* là **`5,4%`**): *Mạt thế* gắn với thảm họa tận thế, sinh tồn và zombie; *Khoa huyễn* tập trung vào khoa học công nghệ, vũ trụ, tinh tế; còn *Dị năng* xoay quanh năng lực siêu nhiên cá nhân.
- **Nhóm `Cung đấu` (`cung_dau`) vs `Gia đấu` (`gia_dau`):** Khác biệt rõ về không gian xã hội giữa hoàng cung – triều chính và gia tộc – phủ đệ, với Jaccard chỉ **`10,9%`**.
- **Nhóm `Huyền huyễn` (`huyen_huyen`), `Dị giới` (`di_gioi`) và `Thám hiểm` (`tham_hiem`):** *Dị giới* đặt trọng tâm vào việc đặt chân sang một thế giới có quy luật khác lạ, *Huyền huyễn* nhấn mạnh yếu tố phép thuật – huyền bí, còn *Thám hiểm* mô tả hành trình khám phá vùng đất bí ẩn hoặc cổ mộ.
- **Nhóm `Ngôn tình` (`ngon_tinh`), `Tổng tài` (`tong_tai`) và `Nữ phụ` (`nu_phu`):** *Tổng tài* và *Nữ phụ* là các phân nhóm có mô-típ nhân vật đặc thù cao nên giữ làm nhãn dự đoán riêng.
- **Nhóm `Quân sự` (`quan_su`) vs `Lịch sử / Dã sử` (`lich_su`):** *Quân sự* bao quát cả quân đội, chiến tranh hiện đại và đời sống quân nhân, khác với phạm vi lịch sử các triều đại quá khứ của `lich_su`.
- **Các nhãn hình thức và nhóm mở (`khac`, `tieu_thuyet`, `doan_van`):** Duy trì theo tần suất thực tế cao trong kho truyện (`2.144`, `584`, `983` truyện gốc).

#### 2.2.3. Loại bỏ các thẻ phân loại theo nguồn gốc quốc gia, khu vực và phi hư cấu
Bốn thẻ **`Việt Nam`**, **`Light Novel`**, **`Đông Phương`** và **`Phương Tây`** phản ánh **xuất xứ quốc gia hoặc bối cảnh địa lý – văn hóa** thay vì thể loại nội dung văn học. Khi đưa 4 thẻ này vào `NON_GENRE_TAGS` (cùng các thẻ sách phi hư cấu như *Phát triển bản thân*, *Tâm linh*, *Kinh doanh*, *Review sách*), tỷ lệ giữ lại trên tập gốc `webtruyen.vn` vẫn đạt **`18.613 / 18.617` (`99,98%`)**.

---

## 3. Kết quả EDA đa nhãn trên `stories.csv` (`20.815` mẫu, `35` nhãn)

- **Chỉ số đa nhãn:** `Label cardinality = 3.0595` nhãn/truyện | `Label density = 0.0874`.
- **Phân bố số nhãn trên mỗi truyện:** 1 nhãn (`3.470`), 2 nhãn (`5.014`), 3 nhãn (`5.445`), 4 nhãn (`3.542`), 5 nhãn (`1.749`), 6 nhãn (`867`), 7 nhãn (`402`), 8 nhãn (`166`), 9 nhãn (`89`), 10 nhãn (`33`), `>=11` nhãn (`38`, tối đa `16` nhãn).
- **Độ dài `summary` (`n_words`):** tối thiểu `15` từ, trung bình `212.19` từ, trung vị `165` từ, tối đa `3.855` từ.
- **Biểu đồ EDA:** [eda_overview.png](../outputs/figures/eda_overview.png).

| STT | Nhãn chuẩn | Tên hiển thị | Nguồn nền (`webtruyen.vn`) | Nguồn bổ sung (+3 nguồn) | Tổng mẫu (`stories.csv`) | Tỷ lệ (%) | Độ dài TB (từ) |
|---|---|---|---:|---:|---:|---:|---:|
| 1 | `ngon_tinh` | Ngôn tình (Nam–Nữ) | 8.557 | +1.092 | **9.649** | 46.36% | 217.3 |
| 2 | `hien_dai` | Hiện đại / Đô thị | 5.480 | +760 | **6.240** | 29.98% | 223.2 |
| 3 | `co_dai` | Cổ đại | 5.788 | +272 | **6.060** | 29.11% | 193.6 |
| 4 | `sung` | Sủng / Ngọt | 4.568 | +240 | **4.808** | 23.10% | 254.8 |
| 5 | `dam_my` | Đam mỹ | 3.921 | +67 | **3.988** | 19.16% | 262.5 |
| 6 | `nu_cuong` | Nữ cường | 3.523 | +242 | **3.765** | 18.09% | 172.4 |
| 7 | `xuyen_khong` | Xuyên không / Xuyên nhanh | 2.299 | +660 | **2.959** | 14.22% | 246.3 |
| 8 | `khac` | Khác | 2.144 | +792 | **2.936** | 14.11% | 294.2 |
| 9 | `trong_sinh` | Trọng sinh | 2.134 | +302 | **2.436** | 11.70% | 220.0 |
| 10 | `huyen_huyen` | Huyền huyễn | 1.733 | +696 | **2.429** | 11.67% | 213.3 |
| 11 | `hai_huoc` | Hài hước | 1.979 | +192 | **2.171** | 10.43% | 208.1 |
| 12 | `nguoc` | Ngược | 1.667 | +45 | **1.712** | 8.22% | 194.0 |
| 13 | `tien_hiep` | Tiên hiệp | 1.217 | +193 | **1.410** | 6.77% | 191.1 |
| 14 | `cung_dau` | Cung đấu | 1.227 | +50 | **1.277** | 6.13% | 184.9 |
| 15 | `dien_van` | Điền văn | 1.069 | +145 | **1.214** | 5.83% | 231.9 |
| 16 | `he_thong` | Hệ thống | 789 | +290 | **1.079** | 5.18% | 247.1 |
| 17 | `doan_van` | Đoản văn | 983 | +73 | **1.056** | 5.07% | 140.7 |
| 18 | `gia_dau` | Gia đấu | 802 | +35 | **837** | 4.02% | 170.9 |
| 19 | `linh_di` | Linh dị / Kinh dị | 619 | +139 | **758** | 3.64% | 220.1 |
| 20 | `di_nang` | Dị năng | 435 | +193 | **628** | 3.02% | 226.5 |
| 21 | `tong_tai` | Tổng tài | 586 | +2 | **588** | 2.82% | 155.4 |
| 22 | `tieu_thuyet` | Tiểu thuyết | 584 | +0 | **584** | 2.81% | 163.2 |
| 23 | `khoa_huyen` | Khoa huyễn | 203 | +315 | **518** | 2.49% | 226.5 |
| 24 | `hoc_duong` | Học đường / Truyện teen | 180 | +330 | **510** | 2.45% | 163.5 |
| 25 | `vong_du` | Võng du / Game | 149 | +337 | **486** | 2.33% | 217.8 |
| 26 | `lich_su` | Lịch sử / Dã sử | 143 | +333 | **476** | 2.29% | 260.9 |
| 27 | `bach_hop` | Bách hợp | 416 | +55 | **471** | 2.26% | 336.5 |
| 28 | `trinh_tham` | Trinh thám | 233 | +222 | **455** | 2.19% | 236.2 |
| 29 | `di_gioi` | Dị giới | 259 | +166 | **425** | 2.04% | 221.2 |
| 30 | `kiem_hiep` | Kiếm hiệp | 320 | +93 | **413** | 1.98% | 203.8 |
| 31 | `mat_the` | Mạt thế | 204 | +209 | **413** | 1.98% | 230.0 |
| 32 | `nu_phu` | Nữ phụ | 119 | +263 | **382** | 1.84% | 248.6 |
| 33 | `quan_su` | Quân sự | 90 | +156 | **246** | 1.18% | 297.3 |
| 34 | `tham_hiem` | Thám hiểm | 18 | +216 | **234** | 1.12% | 231.6 |
| 35 | `quan_truong` | Quan trường | 36 | +35 | **71** | 0.34% | 255.7 |

- **Các cặp nhãn đồng xuất hiện nhiều nhất (`35×35`):** (`ngon_tinh`, `hien_dai`): `3.325`; (`ngon_tinh`, `sung`): `3.217`; (`ngon_tinh`, `co_dai`): `3.014`; (`nu_cuong`, `co_dai`): `2.211`; (`sung`, `hien_dai`): `1.960`; (`ngon_tinh`, `nu_cuong`): `1.905`; (`ngon_tinh`, `khac`): `1.440`; (`ngon_tinh`, `xuyen_khong`): `1.415`.
- *(Phân bố chi tiết từng nhãn trên 3 tập `train / val / test` thuộc công đoạn chia tập của TV2 trong [02_tv2_tien_xu_ly_va_dac_trung.md](02_tv2_tien_xu_ly_va_dac_trung.md).)*

---

## 4. Kiểm tra chất lượng dữ liệu gốc (`summary`) theo từng nguồn & Bàn giao cho TV2

### 4.1. Cách suy luận thiết kế bộ tiêu chí kiểm tra dữ liệu gốc
Trước khi bàn giao `stories.csv` cho TV2 làm sạch và trích xuất đặc trưng, TV1 cần đo lường định lượng các dạng "bẩn" nguyên bản trên văn bản gốc (`summary`) theo từng nguồn website:
1. **Nhóm rò rỉ nhãn (`raw_leakage`, `raw_header`):** Đo tỷ lệ văn án có chứa cụm `"Thể loại: ... Văn án/Giới thiệu:"` hoặc chứa trực tiếp từ khóa tên thể loại (`LEAKAGE_KEYWORDS`) — giúp TV2 định lượng mức độ cần cắt/xóa để chống label leakage.
2. **Nhóm lỗi thu thập & mã hóa (`raw_camel_glue`, `raw_non_nfc`, `raw_html_url`):** Đo tỷ lệ chữ bị dính ranh giới hoa/thường do ngắt thẻ HTML, lỗi dấu tổ hợp Unicode `NFD`, và thẻ HTML/URL/entity còn sót.
3. **Nhóm nhiễu đặc thù từng nguồn & độ dài biên (`raw_boilerplate`, `raw_copyright_en`, `raw_list_post`, `raw_short_30`):** Phát hiện câu mời đọc truyện, đoạn footer bản quyền tiếng Anh của `webnovel.vn`, bài tổng hợp/đề cử tháng lọt từ trang chuyên mục và các văn án gốc ngắn (`< 30` từ).

### 4.2. Bảng tỷ lệ `%` tình trạng văn bản gốc (`summary` trên `stories.csv` — `20.815` mẫu)

| Nguồn | Giữ lại (`stories.csv`) | Tỷ trọng | Số nhãn TB (`card`) | Trung vị từ gốc (`n_words`) |
|---|---:|---:|---:|---:|
| `webtruyen.vn` | 18.566 | 89.20% | 2.93 | 162.0 |
| `truyenfull.live` | 1.696 | 8.15% | **4.22** | 179.5 |
| `metruyenchu.com.vn` | 418 | 2.01% | 4.01 | 205.0 |
| `webnovel.vn` | 135 | 0.65% | 2.95 | 210.0 |
| **TOÀN TẬP** | **20.815** | **100.00%** | **3.06** | **165.0** |

| Tình trạng văn bản gốc (`summary`) | `webtruyen.vn` | `truyenfull.live` | `metruyenchu.com.vn` | `webnovel.vn` | **TOÀN TẬP** |
|---|---:|---:|---:|---:|---:|
| Chứa từ khóa rò rỉ nhãn (`LEAKAGE_KEYWORDS`) | 42.58% (7.905) | **71.76% (1.217)** | 57.18% (239) | 62.22% (84) | **45.38% (9.445)** |
| Có cụm header `Thể loại` / `Văn án` / `Giới thiệu` | 31.41% (5.832) | **47.94% (813)** | 6.70% (28) | 20.74% (28) | **32.19% (6.701)** |
| Dính từ hoa/thường (ngoài whitelist) | 2.41% (448) | 3.83% (65) | **7.18% (30)** | 1.48% (2) | **2.62% (545)** |
| Lỗi Unicode chưa chuẩn NFC | **5.22% (969)** | 2.48% (42) | 4.07% (17) | 4.44% (6) | **4.97% (1.034)** |
| Chứa boilerplate web (`Bạn đang đọc` / `Mời bạn đọc`...) | 4.25% (789) | **5.72% (97)** | 0.48% (2) | 0.74% (1) | **4.27% (889)** |
| Chứa footer bản quyền tiếng Anh | 0.00% (0) | 0.00% (0) | 0.00% (0) | **92.59% (125)** | **0.60% (125)** |
| Văn án gốc ngắn (`< 30` từ) | **0.81% (151)** | 0.65% (11) | 0.48% (2) | 0.00% (0) | **0.79% (164)** |
| Chứa HTML tag / URL / HTML entity | 0.11% (21) | 0.59% (10) | **0.96% (4)** | 0.00% (0) | **0.17% (35)** |
| Bài đề cử / tổng hợp không phải văn án truyện | 0.04% (7) | 0.12% (2) | **0.48% (2)** | 0.00% (0) | **0.05% (11)** |

### 4.3. Nhận xét theo từng nguồn & Yêu cầu kỹ thuật bàn giao cho TV2
- **`webtruyen.vn` (`89.20%`):** Giữ khoảng trắng giữa thẻ HTML khá sạch (`2.41%` dính hoa/thường), nhưng có tỷ lệ lỗi Unicode chưa chuẩn NFC cao nhất (`5.22%`) và nhiều văn án chứa `LEAKAGE_KEYWORDS` (`42.58%`).
- **`truyenfull.live` (`8.15%`):** Cao nhất về mật độ nhãn (`cardinality = 4.22`), header `"Thể loại:"` (`47.94%`), từ khóa rò rỉ (`71.76%`) và boilerplate mời đọc (`5.72%`).
- **`metruyenchu.com.vn` (`2.01%`):** Tỷ lệ dính hoa/thường (`7.18%`), HTML/entity (`0.96%`) và bài đề cử tổng hợp (`0.48%` — `2` mẫu) cao hơn các nguồn khác, đồng thời chứa văn phong dịch convert.
- **`webnovel.vn` (`0.65%`):** Văn án dài đồng đều (0 mẫu `< 30` từ) nhưng **`92.59%` (`125/135`)** mang đoạn footer bản quyền tiếng Anh cố định ở cuối bài.
- **Yêu cầu bàn giao sang Giai đoạn 4 (TV2):** Cần chuẩn hóa NFC (`4.97%`), tách dính hoa/thường trước `.lower()` (`2.62%`), cắt cụm header (`32.19%`), xóa từ khóa rò rỉ (`45.38%`), đồng thời lưu ý lọc bỏ footer bản quyền tiếng Anh của `webnovel.vn`, các dòng metadata (`Editor/Beta/Dịch giả`) và kiểm tra các mẫu bị rút ngắn quá mức sau khi cắt header.

### 4.4. Code Python truy xuất kiểm tra dữ liệu gốc (`stories.csv`)
Đoạn mã sau chạy độc lập trên `data/processed/stories.csv` (đã tích hợp và thực thi trong Cell 7 của [notebooks/01_eda.ipynb](../notebooks/01_eda.ipynb)):

```python
import re, unicodedata
import pandas as pd
from src.config import LEAKAGE_KEYWORDS, STORIES_CSV
from src.preprocessing.clean import CAMELCASE_WHITELIST

df = pd.read_csv(STORIES_CSV, encoding="utf-8")
leak_kws = sorted({unicodedata.normalize("NFC", k.strip().lower()) for k in LEAKAGE_KEYWORDS if k.strip()}, key=len, reverse=True)
leak_re = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(k) for k in leak_kws) + r")(?!\w)", re.IGNORECASE | re.UNICODE)

def has_camel_glue(text: str) -> bool:
    for tok in re.findall(r"\w+", str(text or "")):
        if len(tok) < 3 or tok.lower() in CAMELCASE_WHITELIST:
            continue
        for i in range(1, len(tok)):
            prev, ch, nxt = tok[i - 1], tok[i], (tok[i + 1] if i + 1 < len(tok) else "")
            if (prev.islower() and ch.isupper()) or (prev.isupper() and ch.isupper() and nxt.islower()):
                return True
    return False

s_raw = df["summary"].fillna("").astype(str)
s_title = df["title"].fillna("").astype(str)
df["raw_len"] = s_raw.str.split().str.len()
df["raw_leakage"] = s_raw.apply(lambda t: bool(leak_re.search(unicodedata.normalize("NFC", t))))
df["raw_header"] = s_raw.str.contains(r"thể\s*loại\s*[:\-]|văn\s*án\s*[:\-]|giới\s*thiệu\s*[:\-]", case=False, regex=True)
df["raw_camel_glue"] = s_raw.apply(has_camel_glue)
df["raw_non_nfc"] = s_raw.apply(lambda t: unicodedata.normalize("NFC", t) != t)
df["raw_boilerplate"] = s_raw.str.contains(r"bạn đang đọc truyện|mời bạn đọc|chúc bạn đọc|webtruyen|truyenfull|wikidich|metruyenchu|tangthuvien", case=False, regex=True)
df["raw_copyright_en"] = s_raw.str.contains(r"all rights reserved|shanghai xuanting|vietnamese publication rights|©\s*20", case=False, regex=True)
df["raw_short_30"] = df["raw_len"] < 30
df["raw_html_url"] = s_raw.str.contains(r"<[^>]+>|https?://|www\.|&[a-z]+;", case=False, regex=True)
df["raw_list_post"] = s_title.str.contains(r"đề cử|tổng hợp|review|list truyện|danh sách", case=False, regex=True) | s_raw.str.contains(r"danh sách đề cử|bảng đề cử|list truyện", case=False, regex=True)

sources = ["webtruyen.vn", "truyenfull.live", "metruyenchu.com.vn", "webnovel.vn"]
for m in ["raw_leakage", "raw_header", "raw_camel_glue", "raw_non_nfc", "raw_boilerplate", "raw_copyright_en", "raw_short_30", "raw_html_url", "raw_list_post"]:
    stats = {s: f"{df[df['source'] == s][m].mean() * 100:.2f}%" for s in sources}
    print(f"{m:18s} | ALL={df[m].mean() * 100:5.2f}% | {stats}")
```

---

## 5. Kiểm thử đơn vị ([tests/test_crawler_and_merge.py](../tests/test_crawler_and_merge.py))
- **Kết quả:** **12/12 PASS** (gồm 9 test của TV1 cho phân trang & parser HTML 4 nguồn, gộp thẻ theo URL duy nhất trong `crawl_webtruyen()`, khử trùng `deduplicate_stories()`, chuẩn hóa 42 thẻ $\rightarrow$ 35 nhãn; và 3 test offline cho `url_fetcher.py` do TV4 bổ sung, khớp tổng 34/34 tests toàn dự án).
