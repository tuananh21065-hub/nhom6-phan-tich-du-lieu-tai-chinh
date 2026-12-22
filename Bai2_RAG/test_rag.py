"""Bộ kiểm thử tự động cho hệ thống Financial RAG 2 giai đoạn."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from indexer import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DATA_DIR,
    DEFAULT_EMBEDDING_MODEL,
    chunk_text,
    format_texts_for_embedding,
    index_documents,
    load_embedding_model,
    load_index,
    load_txt_files,
)
from rag_engine import answer_question, build_rag_prompt, retrieve_top_k


class TestFinancialRAG(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.documents = load_txt_files(DEFAULT_DATA_DIR)
        cls.model = load_embedding_model(DEFAULT_EMBEDDING_MODEL)
        cls.index, cls.chunks, cls.meta = index_documents(
            documents=cls.documents,
            model=cls.model,
            model_name=DEFAULT_EMBEDDING_MODEL,
            chunk_size=DEFAULT_CHUNK_SIZE,
            chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        )

    def test_01_load_sample_documents(self) -> None:
        self.assertEqual(len(self.documents), 3)
        sources = {doc["source"] for doc in self.documents}
        self.assertIn("ket_qua_kinh_doanh_vtc_q3_2025.txt", sources)
        self.assertIn("nhan_dinh_thi_truong_vnindex_t10_2025.txt", sources)
        self.assertIn("tin_tuc_ngan_hang_htb_2025.txt", sources)

    def test_02_chunking_invariants(self) -> None:
        sample = ("Đoạn văn bản tài chính mẫu dùng để kiểm tra chia nhỏ dữ liệu. " * 25).strip()
        chunks = chunk_text(sample, source="sample.txt", chunk_size=500, chunk_overlap=100)
        self.assertGreater(len(chunks), 2)
        prev_start = -1
        for item in chunks:
            self.assertGreater(len(item["text"]), 0)
            self.assertLessEqual(len(item["text"]), 500)
            self.assertGreater(item["start_char"], prev_start)
            prev_start = item["start_char"]

        with self.assertRaises(ValueError):
            chunk_text(sample, source="bad.txt", chunk_size=200, chunk_overlap=200)

    def test_03_e5_prefix_formatting(self) -> None:
        texts = ["Doanh thu thuần đạt 1.480 tỷ đồng"]
        self.assertEqual(
            format_texts_for_embedding(texts, DEFAULT_EMBEDDING_MODEL, is_query=False),
            texts,
        )
        self.assertEqual(
            format_texts_for_embedding(texts, "intfloat/multilingual-e5-small", is_query=False),
            ["passage: Doanh thu thuần đạt 1.480 tỷ đồng"],
        )
        self.assertEqual(
            format_texts_for_embedding(texts, "intfloat/multilingual-e5-small", is_query=True),
            ["query: Doanh thu thuần đạt 1.480 tỷ đồng"],
        )

    def test_04_save_and_load_unicode_path_parity(self) -> None:
        query = "Doanh thu thuần và lợi nhuận sau thuế Quý III/2025 của VTC"
        before = retrieve_top_k(
            query=query,
            index=self.index,
            chunks=self.chunks,
            model=self.model,
            model_name=DEFAULT_EMBEDDING_MODEL,
            top_k=3,
        )
        with TemporaryDirectory() as tmp:
            unicode_dir = Path(tmp) / "Thư mục chỉ mục tiếng Việt"
            index_documents(
                documents=self.documents,
                model=self.model,
                model_name=DEFAULT_EMBEDDING_MODEL,
                chunk_size=DEFAULT_CHUNK_SIZE,
                chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                save_dir=unicode_dir,
            )
            loaded_idx, loaded_chunks, loaded_meta = load_index(unicode_dir)

        self.assertEqual(loaded_meta["num_chunks"], len(self.chunks))
        after = retrieve_top_k(
            query=query,
            index=loaded_idx,
            chunks=loaded_chunks,
            model=self.model,
            model_name=DEFAULT_EMBEDDING_MODEL,
            top_k=3,
        )
        self.assertEqual([c["chunk_id"] for c in before], [c["chunk_id"] for c in after])
        for b, a in zip(before, after):
            self.assertAlmostEqual(b["score"], a["score"], places=5)

    def test_05_retrieval_top1_accuracy(self) -> None:
        cases = [
            (
                "Doanh thu thuần và lợi nhuận sau thuế Quý III/2025 của VTC là bao nhiêu?",
                "ket_qua_kinh_doanh_vtc_q3_2025.txt",
            ),
            (
                "Vùng hỗ trợ và kháng cự kỹ thuật của chỉ số VN-Index tháng 10/2025?",
                "nhan_dinh_thi_truong_vnindex_t10_2025.txt",
            ),
            (
                "Tỷ lệ nợ xấu NPL, cổ tức và trái phiếu xanh của ngân hàng HTB?",
                "tin_tuc_ngan_hang_htb_2025.txt",
            ),
        ]
        for query, expected_source in cases:
            results = retrieve_top_k(
                query=query,
                index=self.index,
                chunks=self.chunks,
                model=self.model,
                model_name=DEFAULT_EMBEDDING_MODEL,
                top_k=3,
            )
            self.assertEqual(len(results), 3)
            self.assertEqual(results[0]["source"], expected_source)
            self.assertGreater(results[0]["score"], 0.3)

    def test_06_prompt_augmentation_and_retrieval_only_mode(self) -> None:
        result = answer_question(
            query="Kế hoạch phát hành Trái phiếu Xanh của HTB như thế nào?",
            index=self.index,
            chunks=self.chunks,
            embed_model=self.model,
            embed_model_name=DEFAULT_EMBEDDING_MODEL,
            top_k=3,
            provider="retrieval_only",
        )
        self.assertIn("Chỉ truy xuất FAISS", result["answer"])
        self.assertEqual(len(result["sources"]), 3)
        self.assertIn("NGỮ CẢNH TÀI LIỆU", result["prompt"])
        self.assertIn("CÂU HỎI CỦA NGƯỜI DÙNG", result["prompt"])
        self.assertIn("Không tìm thấy thông tin trong tài liệu được cung cấp.", result["prompt"])

        prompt_direct = build_rag_prompt("Test?", result["sources"])
        self.assertIn("Đoạn 1 - Nguồn:", prompt_direct)

    def test_07_missing_api_key_validation(self) -> None:
        old_key = os.environ.pop("GEMINI_API_KEY", None)
        try:
            with self.assertRaises(ValueError):
                answer_question(
                    query="Doanh thu VTC?",
                    index=self.index,
                    chunks=self.chunks,
                    embed_model=self.model,
                    embed_model_name=DEFAULT_EMBEDDING_MODEL,
                    provider="gemini",
                    api_key="",
                )
        finally:
            if old_key is not None:
                os.environ["GEMINI_API_KEY"] = old_key

    def test_08_streamlit_app_smoke_test(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(Path(__file__).resolve().parent / "app.py"), default_timeout=60)
        at.run()
        self.assertFalse(at.exception, f"AppTest raised exception: {at.exception}")
        self.assertGreater(len(at.metric), 0)

        # Chuyển sang chế độ chỉ truy xuất FAISS để test gửi câu hỏi không cần API key
        at.sidebar.selectbox[1].set_value("Chỉ truy xuất FAISS (Không cần API key)").run()
        at.chat_input[0].set_value("Doanh thu Quý III/2025 của VTC là bao nhiêu?").run()
        self.assertFalse(at.exception, f"AppTest chat raised exception: {at.exception}")
        self.assertEqual(len(at.chat_message), 2)
        self.assertIn("Chỉ truy xuất FAISS", at.chat_message[1].markdown[0].value)


if __name__ == "__main__":
    unittest.main(verbosity=2)
