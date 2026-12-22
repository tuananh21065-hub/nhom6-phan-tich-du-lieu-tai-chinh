"""Giai đoạn 2: Retrieval & Generation — Truy xuất Top-K FAISS, ghép Prompt và gọi LLM."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

from indexer import BASE_DIR, embed_texts

GEMINI_MODELS = ["gemini-4-hydrogen", "gemini-3.5-flash-lite"]
GROQ_MODELS = ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"]
OLLAMA_MODELS = ["qwen2.5:3b", "llama3.2:3b"]

SYSTEM_PROMPT = (
    "Bạn là trợ lý phân tích tài liệu tài chính trung thực và chính xác.\n"
    "BẮT BUỘC tuân thủ các quy tắc sau:\n"
    "1. CHỈ sử dụng thông tin nằm trong phần NGỮ CẢNH TÀI LIỆU được cung cấp.\n"
    "2. KHÔNG suy diễn, KHÔNG tự bổ sung số liệu hoặc kiến thức bên ngoài tài liệu.\n"
    "3. Mọi con số, tỷ lệ, mốc thời gian và sự kiện phải trích dẫn rõ nguồn theo định dạng "
    "[Đoạn X - tên_file].\n"
    "4. Nếu ngữ cảnh không đề cập hoặc không đủ thông tin để trả lời câu hỏi, hãy trả lời thẳng: "
    '"Không tìm thấy thông tin trong tài liệu được cung cấp."'
)


def load_local_env(env_path: str | Path | None = None) -> None:
    """Nạp biến môi trường từ file .env cục bộ nếu tồn tại (không ghi đè biến đã có)."""
    target = Path(env_path) if env_path else BASE_DIR / ".env"
    if not target.is_file():
        return

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


# Bước 2.1 & 2.2: Nhúng câu hỏi và truy xuất Top-K từ FAISS
def retrieve_top_k(
    query: str,
    index: faiss.Index,
    chunks: list[dict],
    model: SentenceTransformer,
    model_name: str,
    top_k: int = 4,
) -> list[dict]:
    """Mã hóa câu hỏi bằng cùng model Embedding và lấy Top-K đoạn tương đồng nhất."""
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Câu hỏi không được để trống.")
    if index is None or index.ntotal == 0 or not chunks:
        raise ValueError("Chỉ mục FAISS đang trống. Hãy thực hiện Giai đoạn 1 trước.")

    query_vector = embed_texts(
        [cleaned_query],
        model=model,
        model_name=model_name,
        is_query=True,
    )
    k = min(max(1, int(top_k)), index.ntotal)
    scores, indices = index.search(query_vector, k)

    results: list[dict] = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
        if idx < 0 or idx >= len(chunks):
            continue
        results.append(
            {
                **chunks[idx],
                "rank": rank,
                "score": float(score),
            }
        )
    return results


# Bước 2.3: Augmentation (Ghép ngữ cảnh và luật chặt vào Prompt)
def build_rag_prompt(query: str, retrieved_chunks: list[dict]) -> str:
    """Tạo prompt hoàn chỉnh chứa ngữ cảnh Top-K, câu hỏi và quy tắc trích dẫn."""
    context_blocks = [
        (
            f"[Đoạn {item['rank']} - Nguồn: {item['source']} | "
            f"Độ tương đồng: {item['score']:.4f}]\n{item['text']}"
        )
        for item in retrieved_chunks
    ]
    context_text = "\n\n---\n\n".join(context_blocks) if context_blocks else "(Không có ngữ cảnh)"

    return (
        "### NGỮ CẢNH TÀI LIỆU\n"
        f"{context_text}\n\n"
        "### CÂU HỎI CỦA NGƯỜI DÙNG\n"
        f"{query.strip()}\n\n"
        "### YÊU CẦU TRẢ LỜI\n"
        "- Trả lời bằng tiếng Việt ngắn gọn, rõ ràng dựa hoàn toàn trên NGỮ CẢNH TÀI LIỆU ở trên.\n"
        "- Ghi rõ nguồn [Đoạn X - tên_file] sau các số liệu hoặc sự kiện được trích dẫn.\n"
        '- Nếu không có dữ kiện trong ngữ cảnh, trả lời đúng câu: '
        '"Không tìm thấy thông tin trong tài liệu được cung cấp."'
    )


# Bước 2.4: Generation (Sinh câu trả lời từ LLM)
def generate_with_gemini(
    prompt: str,
    api_key: str,
    model_name: str = GEMINI_MODELS[0],
) -> str:
    """Gọi Gemini Interactions API bằng SDK google-genai mới."""
    from google import genai

    client = genai.Client(api_key=api_key)
    interaction = client.interactions.create(
        model=model_name,
        system_instruction=SYSTEM_PROMPT,
        input=prompt,
        generation_config={"thinking_level": "low"},
        store=False,
    )
    return (interaction.output_text or "").strip()


def generate_with_groq(
    prompt: str,
    api_key: str,
    model_name: str = GROQ_MODELS[0],
) -> str:
    """Gọi Groq API thông qua giao diện tương thích OpenAI."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
    )
    return (response.choices[0].message.content or "").strip()


def generate_with_ollama(
    prompt: str,
    model_name: str = OLLAMA_MODELS[0],
    base_url: str = "http://localhost:11434",
) -> str:
    """Gọi Ollama chạy 100% offline qua HTTP API cục bộ."""
    endpoint = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": 0.1},
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise ConnectionError(
            f"Không kết nối được tới Ollama tại {endpoint}. "
            "Hãy chắc chắn bạn đã chạy 'ollama serve' và đã pull model."
        ) from exc
    except TimeoutError as exc:
        raise TimeoutError("Ollama phản hồi quá lâu (timeout sau 90 giây).") from exc

    return data.get("message", {}).get("content", "").strip()


def answer_question(
    query: str,
    index: faiss.Index,
    chunks: list[dict],
    embed_model: SentenceTransformer,
    embed_model_name: str,
    top_k: int = 4,
    provider: str = "gemini",
    llm_model: str = GEMINI_MODELS[0],
    api_key: str | None = None,
    ollama_url: str = "http://localhost:11434",
) -> dict:
    """Điều phối trọn vẹn Giai đoạn 2: Retrieval -> Augmentation -> Generation."""
    retrieved = retrieve_top_k(
        query=query,
        index=index,
        chunks=chunks,
        model=embed_model,
        model_name=embed_model_name,
        top_k=top_k,
    )
    prompt = build_rag_prompt(query=query, retrieved_chunks=retrieved)

    normalized_provider = provider.strip().lower()
    if normalized_provider == "retrieval_only":
        top_sources = ", ".join(
            f"Đoạn {item['rank']} ({item['source']}, điểm {item['score']:.4f})"
            for item in retrieved
        )
        answer = (
            "Đang ở chế độ **Chỉ truy xuất FAISS (chưa gọi LLM)**.\n\n"
            f"Đã tìm thấy **{len(retrieved)}** đoạn liên quan nhất: {top_sources}. "
            "Mở mục **Nguồn trích dẫn** và **Prompt đã ghép** bên dưới để xem chi tiết."
        )
        return {"answer": answer, "sources": retrieved, "prompt": prompt}

    if normalized_provider == "gemini":
        key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        if not key:
            raise ValueError(
                "Thiếu GEMINI_API_KEY. Hãy nhập API key ở sidebar hoặc đặt trong file .env."
            )
        answer = generate_with_gemini(prompt=prompt, api_key=key, model_name=llm_model)
    elif normalized_provider == "groq":
        key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
        if not key:
            raise ValueError(
                "Thiếu GROQ_API_KEY. Hãy nhập API key ở sidebar hoặc đặt trong file .env."
            )
        answer = generate_with_groq(prompt=prompt, api_key=key, model_name=llm_model)
    elif normalized_provider == "ollama":
        answer = generate_with_ollama(
            prompt=prompt, model_name=llm_model, base_url=ollama_url
        )
    else:
        raise ValueError(f"Nhà cung cấp LLM không hợp lệ: {provider}")

    return {"answer": answer, "sources": retrieved, "prompt": prompt}
