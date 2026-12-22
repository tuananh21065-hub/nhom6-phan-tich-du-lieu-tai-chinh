"""Giai đoạn 1: Indexing — Nạp tài liệu .txt, chunking, embedding và lưu chỉ mục FAISS."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

EMBEDDING_MODELS = [
    "paraphrase-multilingual-MiniLM-L12-v2",
    "intfloat/multilingual-e5-small",
    "all-MiniLM-L6-v2",
]
DEFAULT_EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 100

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR / "data"
DEFAULT_INDEX_DIR = BASE_DIR / "index_store"


def decode_text_bytes(raw: bytes) -> str:
    """Giải mã bytes văn bản UTF-8 (hỗ trợ BOM) và fallback an toàn."""
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="replace")


# Bước 1.1: Đọc tài liệu thuần văn bản (.txt)
def load_txt_files(data_dir: str | Path = DEFAULT_DATA_DIR) -> list[dict]:
    """Đọc toàn bộ file .txt trong thư mục và bỏ qua file rỗng."""
    directory = Path(data_dir)
    if not directory.exists():
        return []

    documents: list[dict] = []
    for path in sorted(directory.glob("*.txt"), key=lambda p: p.name.lower()):
        text = decode_text_bytes(path.read_bytes()).strip()
        if text:
            documents.append({"source": path.name, "text": text})
    return documents


def load_uploaded_txt_files(uploaded_files: Iterable) -> list[dict]:
    """Đọc các file .txt được tải lên từ st.file_uploader."""
    documents: list[dict] = []
    for uploaded in uploaded_files:
        text = decode_text_bytes(uploaded.getvalue()).strip()
        if text:
            documents.append({"source": uploaded.name, "text": text})
    return documents


# Bước 1.2: Chunking (Chia nhỏ văn bản có chồng lấp ngữ cảnh)
def chunk_text(
    text: str,
    source: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """Cắt văn bản thành các đoạn nhỏ theo cửa sổ trượt (sliding window)."""
    if chunk_size <= 0:
        raise ValueError("chunk_size phải lớn hơn 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap phải nằm trong khoảng [0, chunk_size - 1].")

    normalized = text.replace("\r\n", "\n").strip()
    if not normalized:
        return []

    chunks: list[dict] = []
    total_len = len(normalized)
    start = 0
    idx = 0

    while start < total_len:
        end = min(start + chunk_size, total_len)

        # Lùi nhẹ về ranh giới câu/từ ở nửa sau chunk để tránh cắt ngang từ
        if end < total_len:
            min_break = start + (chunk_size // 2)
            for sep in ("\n\n", "\n", ". ", " "):
                pos = normalized.rfind(sep, min_break, end)
                if pos != -1:
                    end = pos + (1 if sep == ". " else 0)
                    break

        segment = normalized[start:end].strip()
        if segment:
            chunks.append(
                {
                    "chunk_id": f"{source}#chunk_{idx}",
                    "source": source,
                    "chunk_index": idx,
                    "start_char": start,
                    "end_char": end,
                    "text": segment,
                }
            )
            idx += 1

        if end >= total_len:
            break
        start = max(start + 1, end - chunk_overlap)

    return chunks


def chunk_documents(
    documents: list[dict],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """Chia nhỏ danh sách nhiều tài liệu thành danh sách chunk phẳng."""
    all_chunks: list[dict] = []
    for doc in documents:
        all_chunks.extend(
            chunk_text(
                text=doc["text"],
                source=doc["source"],
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return all_chunks


# Bước 1.3: Embedding (Biến đổi văn bản thành vector số thực)
def format_texts_for_embedding(
    texts: list[str], model_name: str, is_query: bool = False
) -> list[str]:
    """Thêm tiền tố chuẩn cho họ model E5 ('passage:' hoặc 'query:')."""
    if "e5" not in model_name.lower():
        return texts
    prefix = "query: " if is_query else "passage: "
    return [f"{prefix}{t}" for t in texts]


def load_embedding_model(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> SentenceTransformer:
    """Nạp mô hình SentenceTransformer chạy local."""
    return SentenceTransformer(model_name)


def embed_texts(
    texts: list[str],
    model: SentenceTransformer,
    model_name: str,
    is_query: bool = False,
) -> np.ndarray:
    """Mã hóa danh sách văn bản thành ma trận float32 đã chuẩn hóa L2."""
    if not texts:
        dim = model.get_sentence_embedding_dimension() or 0
        return np.empty((0, dim), dtype=np.float32)

    prepared = format_texts_for_embedding(texts, model_name=model_name, is_query=is_query)
    vectors = model.encode(
        prepared,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    faiss.normalize_L2(vectors)
    return vectors


# Bước 1.4: Vector Store (Lưu chỉ mục FAISS theo Cosine Similarity)
def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Khởi tạo IndexFlatIP trên vector đã chuẩn hóa L2 (tương đương Cosine Similarity)."""
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("Không có vector embedding hợp lệ để lập chỉ mục FAISS.")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def save_index(
    index: faiss.Index,
    chunks: list[dict],
    metadata: dict,
    index_dir: str | Path = DEFAULT_INDEX_DIR,
) -> None:
    """Lưu chỉ mục FAISS qua serialize bytes để hỗ trợ đường dẫn Unicode trên Windows."""
    target_dir = Path(index_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    serialized = faiss.serialize_index(index).tobytes()
    (target_dir / "faiss.index").write_bytes(serialized)
    (target_dir / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (target_dir / "meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_index(
    index_dir: str | Path = DEFAULT_INDEX_DIR,
) -> tuple[faiss.Index, list[dict], dict]:
    """Đọc lại chỉ mục FAISS, danh sách chunks và metadata từ ổ đĩa."""
    target_dir = Path(index_dir)
    raw_bytes = (target_dir / "faiss.index").read_bytes()
    index = faiss.deserialize_index(np.frombuffer(raw_bytes, dtype=np.uint8))
    chunks = json.loads((target_dir / "chunks.json").read_text(encoding="utf-8"))
    metadata = json.loads((target_dir / "meta.json").read_text(encoding="utf-8"))
    return index, chunks, metadata


def index_documents(
    documents: list[dict],
    model: SentenceTransformer | None = None,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    save_dir: str | Path | None = None,
) -> tuple[faiss.Index, list[dict], dict]:
    """Thực thi trọn vẹn Giai đoạn 1: Chunking -> Embedding -> FAISS Index."""
    if not documents:
        raise ValueError("Danh sách tài liệu đầu vào đang trống.")

    chunks = chunk_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        raise ValueError("Không trích xuất được đoạn văn bản (chunk) nào.")

    active_model = model or load_embedding_model(model_name)
    embeddings = embed_texts(
        [c["text"] for c in chunks],
        model=active_model,
        model_name=model_name,
        is_query=False,
    )
    index = build_faiss_index(embeddings)

    metadata = {
        "embedding_model": model_name,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "num_documents": len(documents),
        "num_chunks": len(chunks),
        "vector_dim": int(embeddings.shape[1]),
        "sources": [doc["source"] for doc in documents],
    }

    if save_dir is not None:
        save_index(index, chunks, metadata, index_dir=save_dir)

    return index, chunks, metadata


if __name__ == "__main__":
    docs = load_txt_files(DEFAULT_DATA_DIR)
    if not docs:
        raise SystemExit(f"Không tìm thấy file .txt nào trong {DEFAULT_DATA_DIR}")

    idx, chunk_list, meta = index_documents(
        docs,
        model_name=DEFAULT_EMBEDDING_MODEL,
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        save_dir=DEFAULT_INDEX_DIR,
    )
    print(f"Đã đọc {meta['num_documents']} tài liệu: {', '.join(meta['sources'])}")
    print(f"Đã tạo {meta['num_chunks']} chunks (size={meta['chunk_size']}, overlap={meta['chunk_overlap']})")
    print(f"Đã lưu FAISS Index ({idx.ntotal} vectors, dim={meta['vector_dim']}) tại: {DEFAULT_INDEX_DIR}")
