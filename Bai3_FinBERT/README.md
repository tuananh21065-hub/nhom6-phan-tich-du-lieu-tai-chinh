# Nhịp Tài Chính

Theo dõi giá gần thời gian thực của **AAPL, NVDA, TSLA, MSFT, AMZN** và **BTC/USD, ETH/USD, SOL/USD, XRP/USD, DOGE/USD**. Tin tiếng Anh đến từ Google News RSS và được FinBERT phân tích theo tài sản hoặc chủ đề tài chính toàn cầu.

```text
Alpaca REST ──────────────────────────┐
                                      ├─ Redpanda → Flink SQL → Redpanda → SQLite → Streamlit
Google News RSS → FinBERT local ──────┘
```

Ở chế độ Live, collector lấy giá đóng của bar một phút mỗi 60 giây và kiểm tra tin mới mỗi 5 phút. Flink kiểm tra giá, thời gian và xác suất, chuẩn hóa dữ liệu sang UTC rồi tính nhãn và điểm cảm xúc. Dashboard tự làm mới với chu kỳ 15 giây khi mở tab. [Alpaca stock bars](https://docs.alpaca.markets/us/reference/stocklatestbars-1) · [Alpaca crypto bars](https://docs.alpaca.markets/us/reference/cryptolatestbars-1) · [Flink Kafka SQL connector](https://nightlies.apache.org/flink/flink-docs-release-2.3/docs/connectors/table/kafka/)

## Cài trên Windows

Cần Docker Desktop đang chạy Linux engine, Docker Compose, Python 3.12 và `uv`. Mở PowerShell tại thư mục chứa `compose.yaml`. Lần đầu Compose tải các image và Kafka SQL connector.

```powershell
uv venv --python 3.12 .venv
$equaraPython = '.\.venv\Scripts\python.exe'
uv pip install --python $equaraPython -r requirements.txt
docker compose up -d --build --wait
```

Nếu dùng Python 3.12 với `pip`, có thể tạo môi trường bằng `py -3.12 -m venv .venv` rồi cài bằng `& .\.venv\Scripts\python.exe -m pip install -r requirements.txt`. Redpanda dùng `127.0.0.1:19092`. Flink UI mở tại [127.0.0.1:8081](http://127.0.0.1:8081).

## Chạy demo Replay

Replay phát các bar và tiêu đề minh họa trong `fixtures/replay.json`. Xác suất trong fixture được tính trước bằng FinBERT local CPU. Chế độ này chạy toàn bộ Redpanda, Flink, SQLite và Streamlit ngay khi đã cài `requirements.txt`.

```powershell
powershell -ExecutionPolicy Bypass -File .\streaming\start-job.ps1 -Mode Replay
& .\.venv\Scripts\python.exe run.py replay --interval 0
$env:EQUARA_MODE = 'replay'
& .\.venv\Scripts\python.exe -m streamlit run dashboard.py --server.address 127.0.0.1
```

Mở [dashboard](http://127.0.0.1:8501) sau khi thấy log xác nhận dữ liệu vào SQLite. `--interval 0` nạp ngay toàn bộ dữ liệu. Chọn `--interval 10` để giãn các đợt phát và mở dashboard ở một cửa sổ PowerShell khác để theo dõi biểu đồ cập nhật. Chế độ Replay được ghi rõ ở đầu dashboard.

Trong **Tin theo tài sản**, chọn mã và khoảng 24 giờ, 3 ngày hoặc 7 ngày. Replay có tiêu đề minh họa trải cả tuần. **Chấm tin mẫu** chạy lại FinBERT trên các tiêu đề trong bộ lọc. **Phân tích tin thực** lấy tiêu đề từ GDELT, tối đa 20 bài phù hợp, rồi chấm bằng FinBERT. Mốc giờ của tin thực là giờ GDELT ghi nhận bài. Hai thao tác cần cài thêm `requirements-live.txt` và chỉ hiển thị kết quả phân tích trong phiên dashboard. [GDELT Project](https://www.gdeltproject.org/)

## Chạy Live

Cài thêm PyTorch CPU và Transformers. Lần đầu FinBERT tải trọng số công khai của `ProsusAI/finbert` từ Hugging Face Hub.

```powershell
uv pip install --python .\.venv\Scripts\python.exe --torch-backend cpu -r requirements-live.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Điền `APCA_API_KEY_ID` và `APCA_API_SECRET_KEY` vào `.env` cho giá cổ phiếu. Crypto và RSS vẫn chạy nếu để trống hai trường. Nguồn cổ phiếu là IEX. Market Clock mặc định gọi tài khoản Alpaca Paper. [Gói Alpaca Market Data](https://docs.alpaca.markets/us/docs/about-market-data-api) · [Alpaca Market Clock](https://docs.alpaca.markets/us/v1.4.2/reference/getclock-1) · [Mô hình FinBERT](https://huggingface.co/ProsusAI/finbert)

```powershell
powershell -ExecutionPolicy Bypass -File .\streaming\start-job.ps1 -Mode Live
& .\.venv\Scripts\python.exe run.py live --once
```

`--once` chạy một lượt và đợi kết quả qua Flink vào SQLite. Khi theo dõi liên tục, dùng `run.py live`. Ở cửa sổ PowerShell khác, mở dashboard Live.

```powershell
$env:EQUARA_MODE = 'live'
& .\.venv\Scripts\python.exe -m streamlit run dashboard.py --server.address 127.0.0.1
```

## Cấu hình và dữ liệu

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY` | Trống | Thông tin xác thực của Alpaca cho cổ phiếu. |
| `APCA_API_BASE_URL` | `https://paper-api.alpaca.markets` | URL Market Clock. Tài khoản live dùng `https://api.alpaca.markets`. |
| `EQUARA_MODE` | `replay` | Chọn dữ liệu dashboard đọc. Collector lấy chế độ từ lệnh `replay` hoặc `live`. |
| `EQUARA_BROKER` | `127.0.0.1:19092` | Địa chỉ Redpanda cho tiến trình Python. |
| `EQUARA_DB_PATH` | `data/<chế độ>.sqlite3` | Đường dẫn SQLite. Nếu đặt riêng, dùng cùng đường dẫn cho collector và dashboard. |

Hai chế độ lưu dữ liệu trong `data/replay.sqlite3` và `data/live.sqlite3` theo mặc định. Redpanda nhận `market.raw` và `news.scored`, rồi Flink ghi vào `market.processed` và `sentiment.processed`, với tiền tố `replay.` hoặc `live.`. Consumer ghi SQLite theo khóa `(mã, thời điểm bar)` hoặc `(phạm vi, mã/chủ đề, mã bài)` trước khi xác nhận offset. Để dừng, dùng `Ctrl+C` trong cửa sổ Python và `docker compose down` cho hạ tầng.

**Điểm cảm xúc** của bài là `P(tích cực) − P(tiêu cực)` trong khoảng `[-1, 1]`. Nhãn dựa trên xác suất cao nhất, với trường hợp hòa lấy Trung lập. Điểm tổng hợp là trung bình các bài khác nhau trong bộ lọc. Giá thay đổi được tính theo phần trăm so với bar trước đó của cùng mã. Dashboard hiển thị riêng thời điểm bar, nguồn giá, trạng thái phiên chính Mỹ và tình trạng cập nhật.

## Kết quả kiểm tra

- Replay qua Flink và SQLite cho đủ **80 bar của 10 tài sản** và **85 mục tin thuộc 84 bài**. Mỗi tài sản có 8 tin minh họa trải trong 7 ngày. Kiểm tra Flink loại đúng bar sai OHLC, dữ liệu sai thời gian và tin có tổng xác suất sai.
- Luồng Live ghi **295 bar của 5/5 crypto** vào SQLite. Một lượt thu thập Google News RSS và chấm bằng FinBERT local CPU ghi **30 mục tin theo 10 tài sản** và **15 mục tin thuộc 5 chủ đề global** qua Flink.
- Sau khi cấu hình khóa Alpaca Paper, luồng Live ghi **60 bar IEX cho mỗi mã trong 5 cổ phiếu** vào SQLite và Market Clock xác nhận phiên chính Mỹ đang mở. Kiểm thử mô phỏng bao phủ đường dẫn API của cổ phiếu, crypto và Market Clock. Chạy bằng `python -m unittest discover -s tests -v`.
