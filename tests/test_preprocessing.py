"""Unit test cho module tiền xử lý văn bản và chống rò rỉ nhãn."""

import unittest

from src.preprocessing.clean import clean_text
from src.preprocessing.leakage import remove_label_leakage
from src.preprocessing.tokenizer import load_stopwords, preprocess_text, tokenize_vietnamese


class TestPreprocessing(unittest.TestCase):
    def test_clean_text_removes_html_url_and_lowercases(self) -> None:
        raw = "<p>Xin CHÀO https://example.com/truyen !!!</p>"
        cleaned = clean_text(raw)
        self.assertEqual(cleaned, "xin chào")

    def test_clean_text_handles_none_and_empty(self) -> None:
        self.assertEqual(clean_text(None), "")
        self.assertEqual(clean_text(""), "")

    def test_remove_label_leakage_strips_genre_names(self) -> None:
        text = "đây là bộ truyện tiên hiệp pha chút ngôn tình rất hay"
        result = remove_label_leakage(text)
        self.assertNotIn("tiên hiệp", result)
        self.assertNotIn("ngôn tình", result)
        self.assertIn("rất hay", result)

    def test_remove_label_leakage_strips_header_genre_block(self) -> None:
        text = "thể loại ngôn tình cận đại làm ruộng văn án vừa xuyên qua cô đã gặp nam chính"
        result = remove_label_leakage(text)
        self.assertNotIn("thể loại", result)
        self.assertNotIn("văn án", result)
        self.assertIn("vừa xuyên qua", result)

    def test_tokenize_filters_stopwords(self) -> None:
        tokens = tokenize_vietnamese("thiếu niên bước vào hành trình", stopwords={"vào"})
        self.assertNotIn("vào", tokens.split())
        self.assertTrue(len(tokens) > 0)

    def test_preprocess_text_end_to_end(self) -> None:
        cleaned, tokens = preprocess_text(
            "<b>Truyện kinh dị</b> tại https://abc.vn ngôi nhà cổ",
            stopwords={"tại"},
        )
        self.assertNotIn("kinh dị", cleaned)
        self.assertNotIn("https", cleaned)
        self.assertIn("ngôi", tokens)

    def test_clean_text_splits_case_boundaries(self) -> None:
        self.assertEqual(clean_text("Góc trên bên tráiĐại Khư"), "góc trên bên trái đại khư")
        self.assertEqual(clean_text("HEEditor: abc HEĐộ dài"), "he editor abc he độ dài")

    def test_clean_text_normalizes_nfd_before_splitting(self) -> None:
        self.assertEqual(clean_text("Thê\u0301Có"), "thế có")

    def test_clean_text_preserves_camelcase_whitelist(self) -> None:
        self.assertEqual(
            clean_text("Dùng WeChat và iPhone xem YouTube"),
            "dùng wechat và iphone xem youtube",
        )

    def test_preprocess_text_strips_joined_header_and_leakage(self) -> None:
        cleaned, tokens = preprocess_text(
            "Tác giả: Nhĩ CănThể loại: Tiên HiệpGiới thiệu:Thiên địa là vạn vật",
            stopwords=set(),
        )
        self.assertNotIn("thể loại", cleaned)
        self.assertNotIn("tiên hiệp", cleaned)
        self.assertIn("thiên địa", cleaned)
        self.assertIn("vạn_vật", tokens)

    def test_clean_text_strips_copyright_cjk_rn_and_splits_digit_upper(self) -> None:
        raw = (
            "Truyệnrn rnMột thiếu niên vipnd2003Hắn đọc modern return "
            "掠天记 【 tu tiên 】 fullrn "
            "© 20xx (year of creation), Shanghai Xuanting Entertainment Information Technology Co., Ltd. "
            "All Rights Reserved. Vietnamese publication rights arranged with China Literature."
        )
        cleaned = clean_text(raw)
        self.assertNotIn("shanghai", cleaned)
        self.assertNotIn("rights", cleaned)
        self.assertNotIn("掠天记", cleaned)
        self.assertNotIn("【", cleaned)
        self.assertNotIn("fullrn", cleaned)
        self.assertNotIn("truyệnrn", cleaned)
        self.assertIn("truyện một thiếu niên vipnd2003 hắn", cleaned)
        self.assertIn("modern return", cleaned)

        zhiyuan_raw = "Cuộc sống nhàn nhã. © Zhiyuan Yuedu (Guangzhou) Literature Information Technology Co., Ltd. All Rights Reserved."
        zhiyuan_cleaned = clean_text(zhiyuan_raw)
        self.assertEqual(zhiyuan_cleaned, "cuộc sống nhàn nhã")

    def test_remove_label_leakage_strips_numeric_metadata_and_keeps_normal_phrases(self) -> None:
        text = "số chương 104 chương tình trạng bản gốc hoàn thành 104 chương giúp nhân vật phát triển bản thân"
        result = remove_label_leakage(text)
        self.assertNotIn("104", result)
        self.assertNotIn("hoàn thành", result)
        self.assertIn("phát triển bản thân", result)

    def test_stopwords_keep_pronouns_and_filter_metadata(self) -> None:
        stopwords = load_stopwords()
        self.assertEqual(len(stopwords), 125)
        for pronoun in ("nàng", "hắn", "anh", "em", "tôi", "ta"):
            self.assertNotIn(pronoun, stopwords)
        for meta in ("editor", "beta", "dịch_giả", "wattpad"):
            self.assertIn(meta, stopwords)

        tokens = tokenize_vietnamese("editor nàng và hắn gặp anh trên đường", stopwords=stopwords)
        tok_list = tokens.split()
        self.assertNotIn("editor", tok_list)
        self.assertIn("nàng", tok_list)
        self.assertIn("hắn", tok_list)
        self.assertIn("anh", tok_list)


if __name__ == "__main__":
    unittest.main()
