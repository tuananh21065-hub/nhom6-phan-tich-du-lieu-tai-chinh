# Phần 1: Vector Embedding & Phân tích Độ tương đồng Văn bản

Ứng dụng web **Streamlit** (kèm chế độ dòng lệnh **CLI**) phục vụ thực nghiệm **Phần 1** của tiểu luận: trích xuất vector nhúng 384 chiều, phân tích ma trận **Cosine Similarity**, kiểm chứng hệ thức hình học giữa Cosine và khoảng cách **Euclid** trên vector chuẩn hóa L2, và trực quan hóa không gian **PCA 2D / 3D** với tỷ lệ trục khóa chuẩn **1:1:1**.

---

## 1. Tính năng chính

- **Đa nguồn Vector Embedding:**
  - Sinh trực tiếp bằng `sentence-transformers` (mặc định `sentence-transformers/all-MiniLM-L6-v2`, hỗ trợ chuyển nhanh sang `paraphrase-multilingual-MiniLM-L12-v2` hoặc nhập mô hình HuggingFace tùy chỉnh).
  - Nạp trực tiếp file `.json` xuất từ **Taubyte Embedder** theo định dạng `{"Văn bản": [float, ...], ...}` và tự động chuẩn hóa L2.
- **Tối ưu hiệu năng & Caching:**
  - Cache mô hình bằng `@st.cache_resource` (tự động nhận diện **GPU CUDA** nếu có, cho phép bật/tắt GPU ngay trên sidebar) và cache kết quả mã hóa + ảnh xuất bằng `@st.cache_data`.
- **5 tab phân tích trực quan trên Streamlit (Plotly tương tác):**
  1. **🏆 Xếp hạng & Kiểm chứng:** Xếp hạng độ tương đồng với đối tượng chuẩn (`Target`), thanh tiến trình Cosine, biểu đồ thanh ngang và kiểm chứng hệ thức $d(A,B) = \sqrt{2(1 - \cos(A,B))}$.
  2. **🔥 Heatmap Cosine (Hình 1.2):** Ma trận nhiệt tương tác (di chuột xem đồng thời Cosine và Euclid), chuyển nhanh giữa ma trận Cosine / Euclid và tải PNG 300 DPI.
  3. **📊 Không gian PCA 2D & 3D (Hình 1.3 & 1.4):** Biểu đồ 2D khóa tỷ lệ `1:1` (tự động tránh chồng chéo nhãn), biểu đồ 3D xoay 360° khóa tỷ lệ `1:1:1` (phép chiếu trực giao kèm đường gióng xuống mặt phẳng PC1–PC2) và biểu đồ phương sai tích lũy.
  4. **📋 Bảng 1.1 & Khám phá Vector:** Hiển thị Bảng 1.1 (Input Length, số chiều, L2 Norm, 5 giá trị đầu tiên) và biểu đồ so sánh đóng góp tích vô hướng $u_i \cdot v_i$ trên từng chiều giữa hai vector bất kỳ.
  5. **💾 Xuất Báo cáo (ZIP / 300 DPI):** Tải lẻ từng file CSV/JSON/PNG hoặc tải trọn bộ `ket_qua_phan_1.zip` chất lượng 300 DPI sẵn sàng chèn vào tiểu luận.
- **Tương thích chế độ CLI:** Chạy độc lập không cần mở trình duyệt để xuất thẳng toàn bộ bảng CSV, JSON và 3 biểu đồ PNG 300 DPI ra thư mục cục bộ.

---

## 2. Cấu trúc thư mục

```text
Bai1_Vector_Embedding/
├── app.py                  # Mã nguồn chính (tự động chạy Streamlit hoặc CLI)
├── requirements.txt        # Danh sách thư viện Python cần thiết
└── README.md               # Hướng dẫn cài đặt, sử dụng và ghi chú kỹ thuật
```

---

## 3. Hướng dẫn cài đặt và chạy

### Bước 1: Di chuyển vào thư mục bài 1 và cài đặt thư viện
```bash
cd Bai1_Vector_Embedding
pip install -r requirements.txt
```

### Bước 2: Khởi chạy giao diện web Streamlit
```bash
streamlit run app.py
```
Sau khi chạy, mở trình duyệt tại địa chỉ hiển thị trên terminal (mặc định `http://localhost:8501`).

> **Gợi ý trên Windows (tránh log cảnh báo của file watcher khi dùng `transformers`):**
> ```bash
> streamlit run app.py --server.fileWatcherType none
> ```

### Chạy chế độ dòng lệnh CLI (tùy chọn)
```bash
# Sinh vector bằng all-MiniLM-L6-v2 và lưu toàn bộ CSV, JSON, PNG (300 DPI) vào output_part1/
python app.py --output-dir output_part1 --no-show

# Hoặc nạp trực tiếp file JSON xuất từ Taubyte Embedder
python app.py --taubyte-json taubyte_embeddings.json --output-dir output_part1 --no-show
```

---

## 4. Kết quả thực nghiệm chuẩn (mặc định `all-MiniLM-L6-v2`)

Với 4 họ tên mặc định (`Phùng Anh Tuấn`, `Hoàng Minh Tùng`, `Nguyễn Đình Tú`, `Nguyễn Anh Vũ`) và đối tượng chuẩn `Target = "Phùng Anh Tuấn"`:

| Hạng | Đối tượng so sánh | Cosine Similarity | Khoảng cách Euclid $d(A,B)$ | Lý thuyết $\sqrt{2(1-\cos)}$ | Sai số $\|\Delta\|$ |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **#1** | **Nguyễn Đình Tú** | **0.5928** | **0.9024** | 0.9024 | `< 1e-7` |
| #2 | Nguyễn Anh Vũ | 0.5305 | 0.9691 | 0.9691 | `< 1e-7` |
| #3 | Hoàng Minh Tùng | 0.4821 | 1.0177 | 1.0177 | `< 1e-7` |

- **Đối tượng gần nhất với `Phùng Anh Tuấn`:** `Nguyễn Đình Tú` (`Cosine = 0.5928`).
- **Cặp gần nhau nhất toàn cục:** `Nguyễn Đình Tú ↔ Nguyễn Anh Vũ` (`Cosine = 0.8283`, $d = 0.5860$).
- **Phương sai giữ lại PCA:**
  - **PCA 2D:** `86.99%` (`PC1 = 46.52%`, `PC2 = 40.47%`).
  - **PCA 3D:** `100.00%` (`PC1 = 46.52%`, `PC2 = 40.47%`, `PC3 = 13.01%`) — bảo toàn trọn vẹn 100% khoảng cách tương đối cho $N = 4$ điểm.

---

## 5. Điểm nhấn kỹ thuật phục vụ báo cáo

- **Khóa tỷ lệ trục chuẩn hình học (`1:1` ở 2D và `1:1:1` ở 3D):** Trên Hình 1.4, cả 3 trục `PC1`, `PC2`, `PC3` dùng chung một độ dài đơn vị (hình lập phương `box_aspect=(1,1,1)`) kết hợp **phép chiếu trực giao (`ortho`)**, loại bỏ hiện tượng kéo giãn trục `PC3` và méo phối cảnh để khoảng cách nhìn thấy trên ảnh khớp đúng thứ tự khoảng cách Euclid thực tế.
- **Kiểm chứng toán học tự động:** Với vector chuẩn hóa đơn vị ($\|A\|_2 = \|B\|_2 = 1$), hệ thức $d(A,B) = \sqrt{2(1 - \cos(A,B))}$ được kiểm chứng trên toàn ma trận với sai số số học cỡ $10^{-8}$ (hoặc $10^{-16}$ ở `float64`).
- **Tối giản phụ thuộc:** Vẽ biểu đồ nhiệt 300 DPI trực tiếp bằng `matplotlib` (không yêu cầu `seaborn`), tự động điều chỉnh màu chữ theo độ sáng từng ô và chống chồng chéo nhãn trên PCA.
