# Nhóm 6 — Phân tích Dữ liệu Tài chính (`nhom6-phan-tich-du-lieu-tai-chinh`)

Kho lưu trữ mã nguồn, kết quả thực nghiệm và báo cáo môn **Phân tích Dữ liệu Tài chính** của **Nhóm 6**.

## Mục lục

| Phần | Thư mục | Tiêu đề | Mô tả ngắn |
| :---: | :--- | :--- | :--- |
| **Phần 1** | [`Bai1_Vector_Embedding/`](./Bai1_Vector_Embedding) | Vector Embedding & Phân tích Độ tương đồng Văn bản | Ứng dụng Streamlit & CLI trích xuất vector nhúng 384 chiều, phân tích Cosine Similarity, khoảng cách Euclid và trực quan hóa PCA 2D/3D (tỷ lệ trục chuẩn 1:1:1). |
| **Phần 2** | [`Bai2_RAG/`](./Bai2_RAG) | Hệ thống Hỏi đáp Tài liệu Tài chính (Financial RAG — 2 Giai đoạn) | Hệ thống RAG 2 giai đoạn (Indexing với FAISS + Retrieval & Generation chống ảo giác) xây dựng bằng Python thuần và Streamlit. |
| **Phần 3** | [`Bai3_FinBERT/`](./Bai3_FinBERT) | **THU THẬP TIN TỨC GẦN THỜI GIAN THỰC VÀ PHÂN TÍCH CẢM XÚC TÀI CHÍNH ĐA THỊ TRƯỜNG VỚI MÔ HÌNH FINBERT** | Hệ thống FinBERT Market Intelligence (2026 Edition) tối ưu GPU CUDA FP16, quét tin gần thời gian thực đa thị trường (Quốc tế, Crypto, Chứng khoán Việt Nam), nén ngữ cảnh theo từ khóa ≤ 512 token, kiểm chứng 3 lớp, Web Dashboard và báo cáo tại [`Bai3_FinBERT/report/`](./Bai3_FinBERT/report). |
