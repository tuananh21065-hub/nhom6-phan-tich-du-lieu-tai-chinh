# Hệ thống Hỏi đáp Tài liệu Tài chính (Financial RAG — 2 Giai đoạn)

Ứng dụng hỏi đáp tài liệu tài chính thuần văn bản (`.txt`) xây dựng hoàn toàn bằng **Python thuần + Streamlit + Sentence-Transformers + FAISS**, tách biệt rõ **2 giai đoạn** để dễ viết báo cáo và bảo vệ đồ án.

---

## 1. Kiến trúc 2 giai đoạn

### Giai đoạn 1: Indexing (`indexer.py`)
1. **Đọc tài liệu thuần văn bản**: Nạp các file `.txt` từ thư mục `data/` hoặc từ người dùng tải lên trên Streamlit (`load_txt_files`, `load_uploaded_txt_files`).
2. **Chunking**: Chia nhỏ văn bản bằng cửa sổ trượt có chồng lấp (`chunk_size = 500` ký tự, `chunk_overlap = 100` ký tự), ưu tiên ngắt ở ranh giới câu/từ để giữ trọn ngữ cảnh (`chunk_text`).
3. **Embedding**: Mã hóa từng chunk thành vector số thực bằng `sentence-transformers` (mặc định `paraphrase-multilingual-MiniLM-L12-v2`, hỗ trợ thêm `intfloat/multilingual-e5-small` và `all-MiniLM-L6-v2`) và chuẩn hóa L2.
4. **Vector Store (FAISS)**: Lưu các vector đã chuẩn hóa L2 vào `faiss.IndexFlatIP` (tương đương **Cosine Similarity**). Chỉ mục được serialize thành bytes (`faiss.serialize_index`) để đọc/ghi ổn định trên đường dẫn Windows chứa tiếng Việt có dấu.

### Giai đoạn 2: Retrieval & Generation (`rag_engine.py`)
1. **Nhúng câu hỏi**: Dùng cùng một model Embedding ở Giai đoạn 1 để mã hóa câu hỏi (tự động gắn tiền tố `query: ` nếu dùng họ model E5).
2. **Retrieval Top-K**: Truy xuất `top_k` đoạn liên quan nhất từ FAISS kèm điểm tương đồng Cosine (`retrieve_top_k`).
3. **Augmentation**: Ghép các đoạn vừa tìm được vào Prompt với **luật chống ảo giác chặt** (`SYSTEM_PROMPT` & `build_rag_prompt`): chỉ dùng ngữ cảnh được cung cấp, bắt buộc trích dẫn `[Đoạn X - tên_file]` cho mọi con số/sự kiện, và trả lời thẳng *"Không tìm thấy thông tin trong tài liệu được cung cấp."* nếu thiếu dữ kiện.
4. **Generation**: Gọi LLM sinh câu trả lời và hiển thị trên Streamlit kèm nguồn trích dẫn, thanh điểm tương đồng Cosine và toàn bộ Prompt đã ghép.

---

## 2. Cấu trúc thư mục

```text
.
├── app.py                  # Giao diện hỏi đáp Streamlit (st.chat_message, st.chat_input, st.file_uploader)
├── indexer.py              # Giai đoạn 1: Đọc .txt, Chunking, Embedding, FAISS Index
├── rag_engine.py           # Giai đoạn 2: Retrieval Top-K, Prompt Augmentation, LLM Generation
├── test_rag.py             # Bộ kiểm thử tự động cho cả 2 giai đoạn & giao diện Streamlit
├── requirements.txt        # Danh sách thư viện gọn nhẹ
├── .env.example            # Mẫu cấu hình API key
├── data/                   # 3 bản tin tài chính .txt mẫu (dữ liệu mô phỏng học tập)
│   ├── ket_qua_kinh_doanh_vtc_q3_2025.txt
│   ├── nhan_dinh_thi_truong_vnindex_t10_2025.txt
│   └── tin_tuc_ngan_hang_htb_2025.txt
└── index_store/            # Thư mục lưu faiss.index, chunks.json, meta.json sau khi chạy indexer.py
```

---

## 3. Hướng dẫn cài đặt và chạy

### Bước 1: Cài thư viện
```bash
pip install -r requirements.txt
```
> **Lưu ý trên Windows:** Với môi trường có Windows Application Control, phiên bản `faiss-cpu==1.10.0` (nằm trong giới hạn `>=1.8.0,<1.16`) hoạt động ổn định.

### Bước 2: Cấu hình API key (tùy chọn)
Sao chép `.env.example` thành `.env` và điền key tương ứng (hoặc nhập trực tiếp trên sidebar của Streamlit):
- **Gemini API (Khuyên dùng):** Lấy key miễn phí tại Google AI Studio.
  - *Ghi chú nâng cấp model:* `gemini-2.5-flash` và SDK `google-generativeai` cũ đã ngừng hỗ trợ (deprecated). Dự án sử dụng **`gemini-4-hydrogen`** (hoặc `gemini-3.5-flash-lite`) thông qua SDK mới **`google-genai`** và **Interactions API** (`client.interactions.create`).
- **Groq API:** Hỗ trợ `llama-3.1-8b-instant` / `llama-3.3-70b-versatile`.
- **Ollama (100% Offline Local):** Cài Ollama và pull `qwen2.5:3b` hoặc `llama3.2:3b` (`ollama pull qwen2.5:3b`) để bảo mật dữ liệu nội bộ không gửi ra ngoài.
- **Chỉ truy xuất FAISS:** Có thể chạy thử trực tiếp trên giao diện mà không cần API key để kiểm tra bước Retrieval & Prompt Augmentation.

### Bước 3: Chạy riêng Giai đoạn 1 (tùy chọn)
```bash
python indexer.py
```
Lệnh này đọc 3 file trong `data/`, tạo chỉ mục FAISS và lưu vào `index_store/`.

### Bước 4: Khởi chạy giao diện Streamlit
```bash
streamlit run app.py
```

### Bước 5: Chạy kiểm thử tự động
```bash
python test_rag.py
```

---

## 4. Bộ câu hỏi mẫu để demo & bảo vệ đồ án

1. **Kiểm tra trích xuất số liệu chính xác (VTC):**
   > *"Doanh thu thuần và lợi nhuận sau thuế Quý III/2025 của VTC là bao nhiêu? Mảng nào tăng trưởng mạnh nhất?"*
2. **Kiểm tra tổng hợp từ bản tin ngân hàng (HTB):**
   > *"Tỷ lệ nợ xấu (NPL), tỷ lệ bao phủ nợ xấu (LLR) và kế hoạch chia cổ tức của ngân hàng HTB như thế nào?"*
3. **Kiểm tra nhận định thị trường (VN-Index):**
   > *"Vùng hỗ trợ và kháng cự kỹ thuật của VN-Index trong tháng 10/2025 là bao nhiêu điểm?"*
4. **Kiểm tra luật chống ảo giác (Out-of-context):**
   > *"Giá cổ phiếu VTC trên sàn HOSE ngày hôm nay là bao nhiêu?"*
   *(Kỳ vọng: Hệ thống từ chối bịa số liệu và trả lời `"Không tìm thấy thông tin trong tài liệu được cung cấp."`)*

---

## 5. Điểm nhấn kỹ thuật phục vụ giải thích khi bảo vệ
- **Cosine Similarity qua `IndexFlatIP`:** Vì mọi vector embedding đều được chuẩn hóa L2 (`||v|| = 1`), tích vô hướng `dot(q, d)` trong FAISS chính xác bằng độ tương đồng Cosine `cos(theta)`.
- **Bảo toàn ngữ cảnh tiếp giáp:** `chunk_overlap = 100` giúp câu hoặc số liệu nằm ở ranh giới cuối đoạn trước không bị mất liên kết với đoạn sau.
- **Độc lập thư viện:** Code thuần Python không phụ thuộc framework điều phối cồng kềnh, dễ đọc từng dòng và tránh lỗi xung đột phiên bản khi đóng gói nộp bài.
