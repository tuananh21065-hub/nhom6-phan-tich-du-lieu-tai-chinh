# Phần 3: THU THẬP TIN TỨC GẦN THỜI GIAN THỰC VÀ PHÂN TÍCH CẢM XÚC TÀI CHÍNH ĐA THỊ TRƯỜNG VỚI MÔ HÌNH FINBERT

**FinBERT Market Intelligence (2026 Optimized Edition)** — Phiên bản khôi phục và nâng cấp toàn diện từ [ProsusAI/finBERT](https://github.com/ProsusAI/finBERT) (`ProsusAI/finbert` trên Hugging Face), tối ưu cho phần cứng hiện đại và nhu cầu thu thập tin tức gần thời gian thực, phân tích cảm xúc tài chính đa thị trường (Quốc tế, Crypto và Chứng khoán Việt Nam).

> Báo cáo chi tiết Phần 3 được lưu tại [`report/phan3_finbert.html`](./report/phan3_finbert.html).

---

## Điểm nâng cấp chính cho thị trường 2026

| Hạng mục | Bản gốc (2019) | Bản nâng cấp (2026) |
| :--- | :--- | :--- |
| **Phần cứng suy luận** | Mặc định chạy `CPU` | Tự động dùng **CUDA GPU (RTX) + FP16 Mixed Precision** (fallback CPU tự động) |
| **Độ dài văn bản** | Cắt cụt cứng ở `64` token | Hỗ trợ **256–512 token** với Fast Rust Tokenizer + Dynamic Padding |
| **Khởi động & Cache** | Gọi mạng HuggingFace & NLTK mỗi lần chạy | **Offline-first cache**, LRU cache kết quả & kiểm chứng **SHA-256** bản gốc |
| **Tin tức thị trường** | Không có (chỉ đọc file tĩnh) | **Quét tin trực tiếp miễn phí** (Yahoo Finance, Google News, BBC Business, CNBC, tùy chọn EODHD) |
| **Tín hiệu thị trường** | Chỉ 3 xác suất thô | **Time-Decay Weighting** (ưu tiên tin mới), **Market Gauge (0–100)**, **Độ phân hóa rủi ro (σ)** |
| **Phân tích báo cáo** | Chỉ file `.txt` (lỗi font UTF-8 trên Windows) | Hỗ trợ **`.pdf`, `.txt`, `.csv`, `.md`** chuẩn UTF-8 + xuất báo cáo CSV/JSON |
| **Danh mục đầu tư** | Không có | **Ma trận danh mục theo tỷ trọng %**, tự động lấy tin cho từng mã & cảnh báo rủi ro |
| **Giao diện & API** | Flask tối giản (`GET /` lỗi 405) | **Web Dashboard hiện đại** tại `GET /` + **tương thích 100%** `POST /` gốc |

---

## Khởi động nhanh (1 lệnh)

```powershell
cd Bai3_FinBERT
pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File start.ps1
```

Mở trình duyệt tại: **http://127.0.0.1:8080/**

---

## Chạy bằng dòng lệnh (CLI)

Phân tích file `.txt`, `.csv` hoặc báo cáo `.pdf`:

```powershell
python scripts/predict.py --text_path test.txt --output_dir output/
```

Tùy chọn bổ sung:
- `--format json` — xuất kết quả dạng JSON
- `--max_length 512` — phân tích câu/đoạn dài tối đa 512 token
- `--batch_size 32` — điều chỉnh batch size trên GPU
- `--cpu` — ép chạy CPU

---

## REST API Endpoints

| Method | Endpoint | Mô tả |
| :--- | :--- | :--- |
| `GET` | `/` | Giao diện Web Dashboard |
| `POST` | `/` | **Tương thích ngược bản gốc**: `{"text": "..."}` |
| `GET` | `/api/health` | Trạng thái GPU/VRAM, tốc độ, kiểm chứng SHA-256 |
| `GET` | `/api/docs` | Danh sách API JSON |
| `POST` | `/api/analyze` | Phân tích chuyên sâu câu/đoạn + Market Gauge |
| `POST` | `/api/analyze/batch` | Phân tích hàng loạt tối đa 500 câu |
| `POST` | `/api/analyze/file` | Upload phân tích file `.pdf`, `.txt`, `.csv` |
| `GET` | `/api/market/news?query=NVDA` | Quét tin thị trường trực tiếp (mọi mã cổ phiếu, Crypto, Gold, VN-Index) |
| `GET` | `/api/market/macro` | Xung nhịp kinh tế vĩ mô toàn cầu (BBC + CNBC + Google Finance) |
| `POST` | `/api/portfolio/analyze` | Phân tích danh mục đầu tư theo tỷ trọng % |

---

## Chạy kiểm thử tự động

```powershell
pytest -v
```

---

## Giấy phép & Tuyên bố miễn trừ

- Mã nguồn khung gốc theo **Apache-2.0 License** (`LICENSE`). Trọng số mô hình `ProsusAI/finbert` thuộc điều khoản của Hugging Face model card.
- Mọi chỉ số cảm xúc và tín hiệu chỉ mang tính tham khảo nghiên cứu, **không phải khuyến nghị đầu tư tài chính**.
