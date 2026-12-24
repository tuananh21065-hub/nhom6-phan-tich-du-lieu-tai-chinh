# Nhóm 6 — Phân tích Dữ liệu Tài chính (`nhom6-phan-tich-du-lieu-tai-chinh`)

Kho lưu trữ mã nguồn, kết quả thực nghiệm và báo cáo môn **Phân tích Dữ liệu Tài chính** của **Nhóm 6**.

## Mục lục

| Phần | Thư mục | Tiêu đề | Mô tả ngắn |
| :---: | :--- | :--- | :--- |
| **Phần 1** | [`Bai1_Vector_Embedding/`](./Bai1_Vector_Embedding) | Vector Embedding & Phân tích Độ tương đồng Văn bản | Ứng dụng Streamlit & CLI trích xuất vector nhúng 384 chiều, phân tích Cosine Similarity, khoảng cách Euclid và trực quan hóa PCA 2D/3D (tỷ lệ trục chuẩn 1:1:1). |
| **Phần 2** | [`Bai2_RAG/`](./Bai2_RAG) | Hệ thống Hỏi đáp Tài liệu Tài chính (Financial RAG — 2 Giai đoạn) | Hệ thống RAG 2 giai đoạn (Indexing với FAISS + Retrieval & Generation chống ảo giác) xây dựng bằng Python thuần và Streamlit. |
| **Phần 3** | [`Bai3_FinBERT/`](./Bai3_FinBERT) | **PHÂN TÍCH DỮ LIỆU TÀI CHÍNH GẦN THỜI GIAN THỰC VỚI NHỊP TÀI CHÍNH** | Ứng dụng **Nhịp Tài Chính** theo dõi giá gần thời gian thực (5 cổ phiếu Mỹ & 5 cặp Crypto qua Alpaca REST) và phân tích cảm xúc tin tức tiếng Anh bằng FinBERT (Google News RSS / GDELT) trên luồng Redpanda → Apache Flink SQL → SQLite → Streamlit (chế độ Replay & Live), kèm báo cáo tại [`Bai3_FinBERT/docs/`](./Bai3_FinBERT/docs). |
