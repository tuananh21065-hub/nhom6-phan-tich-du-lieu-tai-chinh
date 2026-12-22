"""Giao diện Streamlit cho hệ thống Financial RAG 2 giai đoạn."""

from __future__ import annotations

import os

import streamlit as st

from indexer import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DATA_DIR,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_INDEX_DIR,
    EMBEDDING_MODELS,
    index_documents,
    load_embedding_model,
    load_index,
    load_txt_files,
    load_uploaded_txt_files,
)
from rag_engine import (
    GEMINI_MODELS,
    GROQ_MODELS,
    OLLAMA_MODELS,
    answer_question,
    load_local_env,
)

load_local_env()

st.set_page_config(
    page_title="Financial RAG - Hỏi đáp Tài liệu Tài chính",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource(show_spinner="Đang tải mô hình Embedding...")
def get_embedding_model(model_name: str):
    """Cache SentenceTransformer giữa các lần tương tác Streamlit."""
    return load_embedding_model(model_name)


def init_session_state() -> None:
    """Khởi tạo session state và tự động nạp chỉ mục FAISS có sẵn (nếu có)."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "faiss_index" not in st.session_state:
        st.session_state.faiss_index = None
        st.session_state.chunks = []
        st.session_state.index_meta = None
        if (DEFAULT_INDEX_DIR / "faiss.index").exists():
            try:
                idx, chunks, meta = load_index(DEFAULT_INDEX_DIR)
                st.session_state.faiss_index = idx
                st.session_state.chunks = chunks
                st.session_state.index_meta = meta
            except Exception as exc:
                st.warning(f"Không thể tự động nạp chỉ mục có sẵn: {exc}")


init_session_state()

# ==============================================================================
# SIDEBAR: CẤU HÌNH 2 GIAI ĐOẠN
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Cấu hình hệ thống RAG")

    st.subheader("1️⃣ Giai đoạn 1: Indexing")
    uploaded_files = st.file_uploader(
        "Tải lên file tài liệu (.txt)",
        type=["txt"],
        accept_multiple_files=True,
    )
    default_source_idx = 1 if uploaded_files else 0
    source_mode = st.radio(
        "Nguồn dữ liệu lập chỉ mục",
        options=["Dữ liệu mẫu (thư mục data/)", "File .txt vừa tải lên"],
        index=default_source_idx,
    )
    embed_model_name = st.selectbox("Model Embedding", options=EMBEDDING_MODELS, index=0)
    chunk_size = st.slider(
        "Kích thước chunk (chunk_size)",
        min_value=200,
        max_value=1000,
        value=DEFAULT_CHUNK_SIZE,
        step=50,
    )
    max_overlap = min(300, chunk_size - 50)
    chunk_overlap = st.slider(
        "Độ chồng lấp (chunk_overlap)",
        min_value=0,
        max_value=max_overlap,
        value=min(DEFAULT_CHUNK_OVERLAP, max_overlap),
        step=25,
    )

    if st.button("Xây dựng chỉ mục FAISS (Giai đoạn 1)", type="primary", use_container_width=True):
        use_sample = source_mode == "Dữ liệu mẫu (thư mục data/)"
        docs = (
            load_txt_files(DEFAULT_DATA_DIR)
            if use_sample
            else load_uploaded_txt_files(uploaded_files or [])
        )
        if not docs:
            st.error("Không có dữ liệu .txt hợp lệ để lập chỉ mục.")
        else:
            with st.spinner("Đang thực hiện Chunking → Embedding → Lưu FAISS..."):
                emb_model = get_embedding_model(embed_model_name)
                idx, chunks, meta = index_documents(
                    documents=docs,
                    model=emb_model,
                    model_name=embed_model_name,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    save_dir=DEFAULT_INDEX_DIR if use_sample else None,
                )
                st.session_state.faiss_index = idx
                st.session_state.chunks = chunks
                st.session_state.index_meta = meta
            st.success(f"Đã lập chỉ mục {meta['num_chunks']} chunks từ {meta['num_documents']} file!")

    st.divider()
    st.subheader("2️⃣ Giai đoạn 2: Retrieval & Generation")
    top_k = st.slider("Số đoạn truy xuất (top_k)", min_value=1, max_value=8, value=4)

    provider_labels = {
        "Gemini API (Khuyên dùng)": "gemini",
        "Groq API": "groq",
        "Ollama (Offline Local)": "ollama",
        "Chỉ truy xuất FAISS (Không cần API key)": "retrieval_only",
    }
    selected_provider_label = st.selectbox(
        "Mô hình sinh câu trả lời (LLM)",
        options=list(provider_labels.keys()),
        index=0,
    )
    provider = provider_labels[selected_provider_label]

    api_key = ""
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    llm_model = ""

    if provider == "gemini":
        llm_model = st.selectbox("Model Gemini", options=GEMINI_MODELS, index=0)
        api_key = st.text_input(
            "GEMINI_API_KEY",
            value=os.getenv("GEMINI_API_KEY", ""),
            type="password",
        )
        st.caption(
            "Lưu ý: `gemini-2.5-flash` đã ngừng hỗ trợ (deprecated); hệ thống dùng "
            "`gemini-4-hydrogen` qua `google-genai` Interactions API."
        )
    elif provider == "groq":
        llm_model = st.selectbox("Model Groq", options=GROQ_MODELS, index=0)
        api_key = st.text_input(
            "GROQ_API_KEY",
            value=os.getenv("GROQ_API_KEY", ""),
            type="password",
        )
    elif provider == "ollama":
        llm_model = st.selectbox("Model Ollama", options=OLLAMA_MODELS, index=0)
        ollama_url = st.text_input("Ollama Base URL", value=ollama_url)

    if st.button("Xóa lịch sử hội thoại", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ==============================================================================
# KHU VỰC CHÍNH: TRẠNG THÁI CHỈ MỤC & HỎI ĐÁP RAG
# ==============================================================================
st.title("📊 Hệ thống Hỏi đáp Tài liệu Tài chính (Financial RAG)")
st.caption(
    "Kiến trúc 2 giai đoạn tách biệt: **Giai đoạn 1 (Indexing)** với Sentence-Transformers + FAISS Cosine "
    "→ **Giai đoạn 2 (Retrieval & Generation)** với Prompt chống bịa và trích dẫn nguồn."
)

meta = st.session_state.index_meta
if meta is not None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Số tài liệu", meta["num_documents"])
    c2.metric("Số đoạn (Chunks)", meta["num_chunks"])
    c3.metric("Model Embedding", meta["embedding_model"])
    c4.metric("Số chiều vector", meta["vector_dim"])

    if meta["embedding_model"] != embed_model_name:
        st.warning(
            f"Chỉ mục hiện tại đang dùng `{meta['embedding_model']}`, khác với lựa chọn "
            f"`{embed_model_name}` ở sidebar. Hãy nhấn **Xây dựng chỉ mục FAISS (Giai đoạn 1)** để đồng bộ."
        )

    with st.expander("Xem danh sách các đoạn (Chunks) đã lập chỉ mục"):
        for item in st.session_state.chunks:
            st.markdown(f"**{item['chunk_id']}** ({len(item['text'])} ký tự)")
            st.caption(item["text"])
else:
    st.info("Chưa có chỉ mục FAISS nào được nạp. Hãy nhấn **Xây dựng chỉ mục FAISS (Giai đoạn 1)** ở thanh bên trái.")

st.markdown("**Câu hỏi gợi ý kiểm thử nhanh:**")
sample_questions = [
    "Doanh thu thuần và lợi nhuận sau thuế Quý III/2025 của VTC là bao nhiêu?",
    "Tỷ lệ nợ xấu (NPL) và kế hoạch chia cổ tức của ngân hàng HTB như thế nào?",
    "Giá cổ phiếu VTC trên sàn HOSE ngày hôm nay là bao nhiêu?",
]
btn_cols = st.columns(len(sample_questions))
clicked_query = None
for idx_q, q_text in enumerate(sample_questions):
    if btn_cols[idx_q].button(q_text, key=f"sample_q_{idx_q}", use_container_width=True):
        clicked_query = q_text


def render_assistant_details(sources: list[dict], prompt_text: str) -> None:
    """Hiển thị nguồn trích dẫn Top-K kèm Cosine score và Prompt Augmentation."""
    with st.expander("Nguồn trích dẫn & Điểm tương đồng Cosine (Top-K)"):
        for src in sources:
            st.markdown(
                f"**Đoạn {src['rank']}** — `{src['source']}` (`{src['chunk_id']}`) | "
                f"Độ tương đồng: **{src['score']:.4f}**"
            )
            st.progress(max(0.0, min(1.0, float(src["score"]))))
            st.write(src["text"])
    with st.expander("Xem Prompt đã ghép (Bước Augmentation)"):
        st.code(prompt_text, language="markdown")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            render_assistant_details(msg["sources"], msg["prompt"])

chat_input_query = st.chat_input("Nhập câu hỏi về tài liệu tài chính...")
user_query = clicked_query or chat_input_query

if user_query:
    if st.session_state.faiss_index is None or meta is None:
        st.error("Chưa có chỉ mục FAISS. Vui lòng chạy Giai đoạn 1 trước khi đặt câu hỏi.")
    else:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Đang truy xuất FAISS và tổng hợp câu trả lời..."):
                    active_embed_name = meta["embedding_model"]
                    active_embed_model = get_embedding_model(active_embed_name)
                    result = answer_question(
                        query=user_query,
                        index=st.session_state.faiss_index,
                        chunks=st.session_state.chunks,
                        embed_model=active_embed_model,
                        embed_model_name=active_embed_name,
                        top_k=top_k,
                        provider=provider,
                        llm_model=llm_model,
                        api_key=api_key,
                        ollama_url=ollama_url,
                    )
                st.markdown(result["answer"])
                render_assistant_details(result["sources"], result["prompt"])
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"],
                        "prompt": result["prompt"],
                    }
                )
            except Exception as exc:
                error_msg = f"Lỗi xử lý câu hỏi: {exc}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
