#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PHẦN 1: VECTOR EMBEDDING VÀ PHÂN TÍCH ĐỘ TƯƠNG ĐỒNG VĂN BẢN
==========================================================
Phiên bản tối ưu hỗ trợ song song:
  - Giao diện web tương tác bằng Streamlit (tự động cache model & dữ liệu,
    biểu đồ Plotly 2D/3D xoay tự do, so sánh vector, xuất trọn bộ ZIP 300 DPI).
  - Chế độ dòng lệnh (CLI) tương thích hoàn toàn quy trình tiểu luận gốc.

Cách chạy giao diện Streamlit:
    streamlit run app.py

Cách chạy chế độ CLI (xuất file trực tiếp ra thư mục):
    python app.py --output-dir output_part1 --no-show
    python app.py --taubyte-json taubyte_embeddings.json --no-show
"""

from __future__ import annotations

import argparse
import io
import json
import os
import time
import warnings
import zipfile
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore", message="The pynvml package is deprecated")

import matplotlib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances

# ==============================================================================
# CẤU HÌNH MẶC ĐỊNH
# ==============================================================================
DEFAULT_NAMES: List[str] = [
    "Phùng Anh Tuấn",
    "Hoàng Minh Tùng",
    "Nguyễn Đình Tú",
    "Nguyễn Anh Vũ",
]
DEFAULT_TARGET_NAME: str = "Phùng Anh Tuấn"
DEFAULT_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"

MODEL_PRESETS: Dict[str, str] = {
    "all-MiniLM-L6-v2 (Mặc định tiểu luận · 384D)": "sentence-transformers/all-MiniLM-L6-v2",
    "paraphrase-multilingual-MiniLM-L12-v2 (Đa ngôn ngữ · 384D)": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "Tùy chỉnh (nhập tên HuggingFace)...": "__custom__",
}

COLORMAP_OPTIONS: Dict[str, Tuple[str, str]] = {
    "YlGnBu (Chuẩn tiểu luận)": ("YlGnBu", "YlGnBu"),
    "Blues": ("Blues", "Blues"),
    "Viridis": ("Viridis", "viridis"),
    "GnBu": ("GnBu", "GnBu"),
}


def is_running_in_streamlit() -> bool:
    """Kiểm tra script có đang chạy trong phiên Streamlit hay không."""
    try:
        from streamlit.runtime import exists

        return bool(exists())
    except Exception:
        return False


def detect_compute_device() -> Tuple[str, str]:
    """Tự động phát hiện GPU CUDA (nếu có), ngược lại dùng CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            return "cuda", f"GPU · {gpu_name}"
    except Exception:
        pass
    return "cpu", "CPU"


def configure_matplotlib(headless: bool = True) -> None:
    """Cấu hình backend và font hỗ trợ đầy đủ tiếng Việt trên biểu đồ Matplotlib."""
    if headless:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False


def normalize_vectors(vectors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Chuẩn hóa L2 theo từng hàng và trả về (vectors_norm, raw_norms)."""
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError("Ma trận embedding phải có dạng 2 chiều với tối thiểu 2 văn bản và 2 chiều.")
    raw_norms = np.linalg.norm(arr, axis=1)
    safe_norms = np.where(raw_norms == 0, 1.0, raw_norms)[:, np.newaxis]
    return arr / safe_norms, raw_norms


def parse_taubyte_json(
    raw_data: object,
    filter_names: Optional[List[str]] = None,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """
    Đọc và kiểm tra định dạng JSON embedding từ Taubyte Embedder:
        { "Tên 1": [float, ...], "Tên 2": [float, ...], ... }
    """
    if not isinstance(raw_data, dict) or len(raw_data) < 2:
        raise ValueError("File JSON phải là đối tượng dict chứa tối thiểu 2 cặp {văn bản: vector}.")

    if filter_names:
        missing = [name for name in filter_names if name not in raw_data]
        if missing:
            raise KeyError(f"Thiếu văn bản trong file JSON: {missing}")
        selected_names = list(filter_names)
    else:
        selected_names = [str(k).strip() for k in raw_data.keys() if str(k).strip()]

    vectors_list: List[List[float]] = []
    expected_dim: Optional[int] = None
    for name in selected_names:
        vec = raw_data[name]
        if not isinstance(vec, (list, tuple)) or len(vec) < 2:
            raise ValueError(f"Vector của '{name}' không hợp lệ (cần mảng số >= 2 chiều).")
        if expected_dim is None:
            expected_dim = len(vec)
        elif len(vec) != expected_dim:
            raise ValueError(
                f"Vector của '{name}' có {len(vec)} chiều, không khớp với {expected_dim} chiều."
            )
        vectors_list.append([float(x) for x in vec])

    vectors_norm, raw_norms = normalize_vectors(np.array(vectors_list, dtype=np.float64))
    return selected_names, vectors_norm, raw_norms


def build_summary_dataframe(
    names: List[str],
    embeddings: np.ndarray,
    raw_norms: Optional[np.ndarray] = None,
    decimals: int = 6,
) -> pd.DataFrame:
    """Tạo Bảng 1.1: Tóm tắt thông số và 5 giá trị đầu tiên của Embedding Vector."""
    rows = []
    for idx, (name, vec) in enumerate(zip(names, embeddings), start=1):
        first_5 = ", ".join(f"{val:.{decimals}f}" for val in vec[:5]) + ", ..."
        row = {
            "STT": idx,
            "Họ và tên (Input Text)": name,
            "Input Length": len(name),
            "Số chiều": int(vec.shape[0]),
            "L2 Norm": round(float(np.linalg.norm(vec)), 6),
            "5 giá trị đầu tiên của Embedding Vector": first_5,
        }
        if raw_norms is not None:
            row["Raw L2 Norm (trước chuẩn hóa)"] = round(float(raw_norms[idx - 1]), 6)
        rows.append(row)
    return pd.DataFrame(rows)


def compute_analysis_metrics(
    names: List[str],
    target_name: str,
    embeddings: np.ndarray,
) -> Dict[str, object]:
    """Tính ma trận Cosine Similarity, khoảng cách Euclid, kiểm chứng hệ thức và bảng xếp hạng."""
    cos_matrix = np.clip(cosine_similarity(embeddings), -1.0, 1.0)
    euclid_matrix = euclidean_distances(embeddings)
    formula_matrix = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - cos_matrix)))
    diff_matrix = np.abs(euclid_matrix - formula_matrix)

    df_cos = pd.DataFrame(cos_matrix, index=names, columns=names)
    df_euclid = pd.DataFrame(euclid_matrix, index=names, columns=names)

    target_idx = names.index(target_name)
    ranking_rows = []
    for i, name in enumerate(names):
        if i == target_idx:
            continue
        cos_val = float(cos_matrix[target_idx, i])
        d_euclid = float(euclid_matrix[target_idx, i])
        d_formula = float(formula_matrix[target_idx, i])
        ranking_rows.append(
            {
                "Đối tượng so sánh": name,
                "Cosine Similarity": cos_val,
                "Khoảng cách Euclid d(A,B)": d_euclid,
                "Lý thuyết √(2(1-cos))": d_formula,
                "Sai số |Δ|": abs(d_euclid - d_formula),
            }
        )

    ranking_rows.sort(key=lambda item: item["Cosine Similarity"], reverse=True)
    for rank, row in enumerate(ranking_rows, start=1):
        row["Hạng"] = rank

    df_ranking = pd.DataFrame(
        ranking_rows,
        columns=[
            "Hạng",
            "Đối tượng so sánh",
            "Cosine Similarity",
            "Khoảng cách Euclid d(A,B)",
            "Lý thuyết √(2(1-cos))",
            "Sai số |Δ|",
        ],
    )

    return {
        "target_idx": target_idx,
        "cos_matrix": cos_matrix,
        "euclid_matrix": euclid_matrix,
        "df_cos": df_cos,
        "df_euclid": df_euclid,
        "df_ranking": df_ranking,
        "closest_name": df_ranking.iloc[0]["Đối tượng so sánh"],
        "closest_cos": float(df_ranking.iloc[0]["Cosine Similarity"]),
        "closest_euclid": float(df_ranking.iloc[0]["Khoảng cách Euclid d(A,B)"]),
        "max_formula_error": float(np.max(diff_matrix)),
    }


def compute_pca(embeddings: np.ndarray, n_components: int) -> Tuple[np.ndarray, np.ndarray]:
    """Tính giảm chiều PCA với số thành phần an toàn theo kích thước dữ liệu."""
    max_k = min(n_components, embeddings.shape[0], embeddings.shape[1])
    pca = PCA(n_components=max_k)
    coords = pca.fit_transform(embeddings)
    var_pct = pca.explained_variance_ratio_ * 100.0
    return coords, var_pct


# ==============================================================================
# BIỂU ĐỒ MATPLOTLIB 300 DPI (XUẤT BÁO CÁO & CLI — KHÔNG CẦN SEABORN)
# ==============================================================================
def render_heatmap_matplotlib(
    df_cos: pd.DataFrame,
    model_short_name: str,
    cmap_name: str = "YlGnBu",
):
    """Vẽ Hình 1.2 chất lượng báo cáo (300 DPI) trực tiếp bằng Matplotlib."""
    import matplotlib.pyplot as plt

    values = df_cos.to_numpy(dtype=np.float64)
    labels = list(df_cos.index)
    n = len(labels)
    side = max(6.8, min(12.0, 4.6 + 0.72 * n))

    fig, ax = plt.subplots(figsize=(side + 0.8, side))
    im = ax.imshow(values, cmap=cmap_name, vmin=0.0, vmax=1.0, aspect="equal")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Cosine Similarity", fontsize=10)

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=9.5)
    ax.set_yticklabels(labels, fontsize=9.5)

    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    cmap_obj = plt.get_cmap(cmap_name)
    font_size = 9.5 if n <= 6 else 8.0
    for i in range(n):
        for j in range(n):
            val = values[i, j]
            r, g, b, _ = cmap_obj(np.clip(val, 0.0, 1.0))
            luminance = 0.299 * r + 0.587 * g + 0.114 * b
            text_color = "white" if luminance < 0.52 else "#111827"
            ax.text(
                j,
                i,
                f"{val:.4f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=font_size,
                fontweight="bold" if i == j else "normal",
            )

    ax.set_title(
        f"Ma trận độ tương đồng Cosine Similarity ({model_short_name})",
        fontsize=11.5,
        fontweight="bold",
        pad=14,
    )
    fig.tight_layout()
    return fig


def _compute_2d_label_layout(
    coords_2d: np.ndarray,
    target_idx: int,
) -> Tuple[List[Tuple[float, float, str, str]], Dict[int, Tuple[float, float]]]:
    """
    Tính vị trí nhãn điểm (offset pt + căn lề) và tọa độ nhãn cạnh Cosine trên PCA 2D
    nhằm tránh chồng chéo khi các điểm hoặc tia nằm sát nhau.
    """
    n = coords_2d.shape[0]
    span_x = max(float(np.ptp(coords_2d[:, 0])), 1e-6)
    span_y = max(float(np.ptp(coords_2d[:, 1])), 1e-6)
    norm_pts = np.column_stack(
        [(coords_2d[:, 0] - coords_2d[:, 0].mean()) / span_x, (coords_2d[:, 1] - coords_2d[:, 1].mean()) / span_y]
    )

    point_offsets: List[Tuple[float, float, str, str]] = []
    for i in range(n):
        rx, ry = 0.0, 0.0
        for j in range(n):
            if i == j:
                continue
            dx = norm_pts[i, 0] - norm_pts[j, 0]
            dy = norm_pts[i, 1] - norm_pts[j, 1]
            dist2 = dx * dx + dy * dy + 0.04
            rx += dx / dist2
            ry += dy / dist2
        if abs(rx) < 1e-6 and abs(ry) < 1e-6:
            rx, ry = 1.0, 1.0
        norm_r = float(np.hypot(rx, ry))
        ux, uy = rx / norm_r, ry / norm_r
        ox = 11.0 * ux
        oy = 11.0 * uy
        if abs(ox) < 4.0:
            ox = 9.0 if ux >= 0 else -9.0
        if abs(oy) < 4.0:
            oy = 8.0 if uy >= 0 else -8.0
        ha = "left" if ox >= 0 else "right"
        va = "bottom" if oy >= 0 else "top"
        point_offsets.append((ox, oy, ha, va))

    # Sắp xếp các tia theo góc để so le vị trí nhãn cos=... nếu hai tia gần nhau
    rays = []
    for i in range(n):
        if i == target_idx:
            continue
        dx = coords_2d[i, 0] - coords_2d[target_idx, 0]
        dy = coords_2d[i, 1] - coords_2d[target_idx, 1]
        angle = float(np.arctan2(dy, dx))
        rays.append((angle, i, dx, dy))
    rays.sort(key=lambda item: item[0])

    edge_positions: Dict[int, Tuple[float, float]] = {}
    t_schedule = [0.50] * len(rays)
    for k in range(1, len(rays)):
        prev_angle = rays[k - 1][0]
        curr_angle = rays[k][0]
        if abs(curr_angle - prev_angle) < 0.45:  # ~26 độ
            if t_schedule[k - 1] == 0.50:
                t_schedule[k - 1] = 0.62
                t_schedule[k] = 0.36
            else:
                t_schedule[k] = 0.64 if t_schedule[k - 1] < 0.5 else 0.36

    for (angle, i, dx, dy), t in zip(rays, t_schedule):
        px = coords_2d[target_idx, 0] + t * dx
        py = coords_2d[target_idx, 1] + t * dy
        edge_positions[i] = (float(px), float(py))

    return point_offsets, edge_positions


def render_pca_2d_matplotlib(
    names: List[str],
    target_idx: int,
    coords_2d: np.ndarray,
    var_2d: np.ndarray,
    cos_matrix: np.ndarray,
    show_edge_labels: bool = True,
):
    """Vẽ Hình 1.3 (PCA 2D) chất lượng báo cáo (300 DPI), khóa tỷ lệ 2 trục 1:1 và chống chồng chéo nhãn."""
    import matplotlib.pyplot as plt

    point_offsets, edge_positions = _compute_2d_label_layout(coords_2d, target_idx)
    other_indices = [i for i in range(len(names)) if i != target_idx]
    closest_idx = max(other_indices, key=lambda idx: cos_matrix[target_idx, idx])

    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    for i in range(len(names)):
        if i == target_idx:
            continue
        is_closest = i == closest_idx
        x_vals = [coords_2d[target_idx, 0], coords_2d[i, 0]]
        y_vals = [coords_2d[target_idx, 1], coords_2d[i, 1]]
        ax.plot(
            x_vals,
            y_vals,
            linestyle="--",
            color="#ef4444" if is_closest else "#64748b",
            alpha=0.88 if is_closest else 0.72,
            linewidth=1.55 if is_closest else 1.2,
            zorder=2,
        )
        if show_edge_labels:
            ex, ey = edge_positions[i]
            ax.text(
                ex,
                ey,
                f"cos={cos_matrix[target_idx, i]:.4f}",
                fontsize=8.8,
                color="#991b1b" if is_closest else "#1e293b",
                ha="center",
                va="center",
                bbox=dict(
                    boxstyle="round,pad=0.22",
                    facecolor="white",
                    alpha=0.92,
                    edgecolor="#fca5a5" if is_closest else "#cbd5e1",
                ),
                zorder=4,
            )

    for i, name in enumerate(names):
        is_target = i == target_idx
        is_closest = i == closest_idx
        ox, oy, ha, va = point_offsets[i]
        point_color = "#dc2626" if is_target else ("#059669" if is_closest else "#2563eb")
        text_color = "#991b1b" if is_target else ("#065f46" if is_closest else "#0f172a")
        ax.scatter(
            coords_2d[i, 0],
            coords_2d[i, 1],
            s=250 if is_target else 125,
            c=point_color,
            marker="*" if is_target else "o",
            edgecolors="white",
            linewidths=0.9,
            zorder=5,
        )
        ax.annotate(
            name,
            (coords_2d[i, 0], coords_2d[i, 1]),
            textcoords="offset points",
            xytext=(ox, oy),
            ha=ha,
            va=va,
            fontsize=10,
            fontweight="bold" if (is_target or is_closest) else "normal",
            color=text_color,
            zorder=6,
        )

    # Khóa tỷ lệ 2 trục PC1 : PC2 = 1 : 1 để bảo toàn hình học khoảng cách trên mặt phẳng chiếu
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(x=0.28, y=0.22)
    ax.set_title(
        f"Biểu diễn {len(names)} Embedding Vector trên không gian 2D bằng PCA (Tổng phương sai: {var_2d.sum():.2f}%)",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel(f"PC1 ({var_2d[0]:.2f}%)", fontsize=10)
    ax.set_ylabel(f"PC2 ({var_2d[1]:.2f}%)" if len(var_2d) > 1 else "PC2 (0.00%)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    return fig


def _compute_equal_3d_bounds(
    coords_3d: np.ndarray,
    pad_ratio: float = 0.22,
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], float]:
    """Tính giới hạn 3 trục có cùng độ rộng tuyệt đối (hình lập phương tỷ lệ 1:1:1)."""
    mins = coords_3d.min(axis=0)
    maxs = coords_3d.max(axis=0)
    centers = (mins + maxs) / 2.0
    max_span = max(float(np.max(maxs - mins)), 1e-4)
    half = (max_span / 2.0) * (1.0 + pad_ratio)
    xlim = (float(centers[0] - half), float(centers[0] + half))
    ylim = (float(centers[1] - half), float(centers[1] + half))
    zlim = (float(centers[2] - half), float(centers[2] + half))
    return xlim, ylim, zlim, float(2.0 * half)


def render_pca_3d_matplotlib(
    names: List[str],
    target_idx: int,
    coords_3d: np.ndarray,
    var_3d: np.ndarray,
    cos_matrix: np.ndarray,
    show_edge_labels: bool = True,
    elev: float = 42.0,
    azim: float = -158.0,
):
    """
    Vẽ Hình 1.4 (PCA 3D) chất lượng báo cáo (300 DPI):
      - Khóa chặt tỷ lệ 3 trục PC1 : PC2 : PC3 = 1 : 1 : 1 (cùng độ dài đơn vị & box lập phương).
      - Dùng phép chiếu trực giao (orthographic) để triệt tiêu méo phối cảnh gần/xa.
      - Đường gióng xuống mặt phẳng PC1-PC2 giúp nhận diện trực quan thành phần PC3.
    """
    import matplotlib.pyplot as plt

    other_indices = [i for i in range(len(names)) if i != target_idx]
    closest_idx = max(other_indices, key=lambda idx: cos_matrix[target_idx, idx])
    farthest_idx = min(other_indices, key=lambda idx: cos_matrix[target_idx, idx])

    fig = plt.figure(figsize=(8.8, 7.2))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_proj_type("ortho")

    xlim, ylim, zlim, box_span = _compute_equal_3d_bounds(coords_3d, pad_ratio=0.22)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_zlim(*zlim)
    ax.set_box_aspect((1.0, 1.0, 1.0))
    z_floor = zlim[0]

    # Đường gióng thẳng đứng xuống đáy (z = z_floor) để cảm nhận rõ cao độ PC3
    for i in range(len(names)):
        ax.plot(
            [coords_3d[i, 0], coords_3d[i, 0]],
            [coords_3d[i, 1], coords_3d[i, 1]],
            [z_floor, coords_3d[i, 2]],
            linestyle=":",
            color="#94a3b8",
            alpha=0.62,
            linewidth=1.0,
        )
        ax.scatter(
            coords_3d[i, 0],
            coords_3d[i, 1],
            z_floor,
            s=22,
            c="#94a3b8",
            alpha=0.45,
            depthshade=False,
        )

    # Vẽ đoạn nối từ Target và nhãn Cosine
    for i in range(len(names)):
        if i == target_idx:
            continue
        is_closest = i == closest_idx
        is_farthest = i == farthest_idx
        xs = [coords_3d[target_idx, 0], coords_3d[i, 0]]
        ys = [coords_3d[target_idx, 1], coords_3d[i, 1]]
        zs = [coords_3d[target_idx, 2], coords_3d[i, 2]]
        ax.plot(
            xs,
            ys,
            zs,
            linestyle="--",
            color="#ef4444" if is_closest else "#64748b",
            alpha=0.92 if is_closest else 0.72,
            linewidth=1.65 if is_closest else 1.2,
        )
        if show_edge_labels:
            t = 0.44 if is_closest else (0.64 if is_farthest else 0.50)
            lx = xs[0] + t * (xs[1] - xs[0])
            ly = ys[0] + t * (ys[1] - ys[0])
            lz = zs[0] + t * (zs[1] - zs[0])
            ax.text(
                float(lx),
                float(ly),
                float(lz),
                f"cos={cos_matrix[target_idx, i]:.4f}",
                fontsize=8.3,
                color="#991b1b" if is_closest else "#1e293b",
                ha="center",
                va="center",
                bbox=dict(
                    boxstyle="round,pad=0.20",
                    facecolor="white",
                    alpha=0.92,
                    edgecolor="#fca5a5" if is_closest else "#cbd5e1",
                ),
            )

    # Vẽ điểm và đặt nhãn lệch hướng ngược với Target để tránh cắt ngang đường nối
    centroid = coords_3d.mean(axis=0)
    for i, name in enumerate(names):
        is_target = i == target_idx
        is_closest = i == closest_idx
        point_color = "#dc2626" if is_target else ("#059669" if is_closest else "#2563eb")
        text_color = "#991b1b" if is_target else ("#065f46" if is_closest else "#0f172a")

        ax.scatter(
            coords_3d[i, 0],
            coords_3d[i, 1],
            coords_3d[i, 2],
            s=260 if is_target else 130,
            c=point_color,
            marker="*" if is_target else "o",
            edgecolors="white",
            linewidths=0.75,
            depthshade=False,
        )

        ref_vec = coords_3d[i] - (centroid if is_target else coords_3d[target_idx])
        xy_norm = float(np.hypot(ref_vec[0], ref_vec[1]))
        if xy_norm > 1e-6:
            ux, uy = ref_vec[0] / xy_norm, ref_vec[1] / xy_norm
        else:
            ux, uy = 0.0, 0.0

        if is_target:
            tx = coords_3d[i, 0] + 0.02 * box_span * ux
            ty = coords_3d[i, 1] + 0.02 * box_span * uy
            tz = coords_3d[i, 2] + 0.055 * box_span
            ha = "left"
        elif is_closest:
            tx = coords_3d[i, 0] + 0.055 * box_span * ux
            ty = coords_3d[i, 1] + 0.055 * box_span * uy
            tz = coords_3d[i, 2] + 0.055 * box_span
            ha = "right"
        else:
            tx = coords_3d[i, 0] + 0.02 * box_span * ux
            ty = coords_3d[i, 1] + 0.02 * box_span * uy
            tz = coords_3d[i, 2] + 0.055 * box_span
            ha = "left"

        ax.text(
            float(tx),
            float(ty),
            float(tz),
            name,
            fontsize=9.5,
            fontweight="bold" if (is_target or is_closest) else "normal",
            color=text_color,
            ha=ha,
            va="bottom",
        )

    ax.set_title(
        f"Biểu diễn {len(names)} Embedding Vector trên không gian 3D bằng PCA\n"
        f"(Tổng phương sai: {var_3d.sum():.2f}% · Khóa tỷ lệ 3 trục 1:1:1)",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel(f"PC1 ({var_3d[0]:.2f}%)", labelpad=10)
    ax.set_ylabel(f"PC2 ({var_3d[1]:.2f}%)", labelpad=10)
    ax.set_zlabel(f"PC3 ({var_3d[2]:.2f}%)", labelpad=10)
    ax.view_init(elev=elev, azim=azim)
    fig.tight_layout()
    return fig


def figure_to_png_bytes(fig, dpi: int = 300) -> bytes:
    """Chuyển Figure Matplotlib sang mảng bytes PNG độ phân giải cao và giải phóng bộ nhớ."""
    import matplotlib.pyplot as plt

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


# ==============================================================================
# BIỂU ĐỒ PLOTLY TƯƠNG TÁC (CHO GIAO DIỆN STREAMLIT)
# ==============================================================================
def build_plotly_heatmap(
    df_cos: pd.DataFrame,
    df_euclid: pd.DataFrame,
    colorscale: str = "YlGnBu",
    decimals: int = 4,
):
    import plotly.graph_objects as go

    labels = list(df_cos.index)
    z_cos = df_cos.to_numpy(dtype=np.float64)
    z_euc = df_euclid.to_numpy(dtype=np.float64)

    text_vals = [[f"{val:.{decimals}f}" for val in row] for row in z_cos]
    custom_hover = np.dstack([z_cos, z_euc])

    fig = go.Figure(
        data=go.Heatmap(
            z=z_cos,
            x=labels,
            y=labels,
            text=text_vals,
            texttemplate="%{text}",
            textfont={"size": 12},
            customdata=custom_hover,
            hovertemplate=(
                "<b>%{y}</b> ↔ <b>%{x}</b><br>"
                "Cosine Similarity: <b>%{customdata[0]:.6f}</b><br>"
                "Khoảng cách Euclid: <b>%{customdata[1]:.6f}</b>"
                "<extra></extra>"
            ),
            colorscale=colorscale,
            zmin=0.0,
            zmax=1.0,
            xgap=2,
            ygap=2,
            colorbar=dict(title="Cosine", thickness=16),
        )
    )
    height = max(420, min(680, 260 + 52 * len(labels)))
    fig.update_layout(
        title="Ma trận độ tương đồng Cosine Similarity (tương tác)",
        height=height,
        margin=dict(l=20, r=20, t=56, b=30),
        xaxis=dict(side="bottom", tickangle=-18),
        yaxis=dict(autorange="reversed", scaleanchor="x", scaleratio=1),
    )
    return fig


def build_plotly_ranking_bar(df_ranking: pd.DataFrame, target_name: str, decimals: int = 4):
    import plotly.graph_objects as go

    ordered = df_ranking.iloc[::-1]
    colors = [
        "#0ea5e9" if rank > 1 else "#ef4444"
        for rank in ordered["Hạng"].tolist()
    ]
    fig = go.Figure(
        data=go.Bar(
            y=ordered["Đối tượng so sánh"],
            x=ordered["Cosine Similarity"],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.{decimals}f}" for v in ordered["Cosine Similarity"]],
            textposition="outside",
            customdata=ordered[["Khoảng cách Euclid d(A,B)", "Hạng"]].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b> (Hạng #%{customdata[1]:.0f})<br>"
                "Cosine Similarity: <b>%{x:.6f}</b><br>"
                "Khoảng cách Euclid: <b>%{customdata[0]:.6f}</b>"
                "<extra></extra>"
            ),
        )
    )
    max_x = max(1.0, float(ordered["Cosine Similarity"].max()) * 1.16)
    fig.update_layout(
        title=f"Xếp hạng độ tương đồng Cosine với '{target_name}'",
        xaxis=dict(title="Cosine Similarity", range=[0, min(1.12, max_x)]),
        yaxis=dict(title=""),
        height=max(290, 90 + 58 * len(ordered)),
        margin=dict(l=20, r=40, t=52, b=30),
        showlegend=False,
    )
    return fig


def build_plotly_pca_2d(
    names: List[str],
    target_idx: int,
    closest_name: str,
    coords_2d: np.ndarray,
    var_2d: np.ndarray,
    cos_matrix: np.ndarray,
    euclid_matrix: np.ndarray,
    show_edge_labels: bool = True,
):
    import plotly.graph_objects as go

    point_offsets, edge_positions = _compute_2d_label_layout(coords_2d, target_idx)
    fig = go.Figure()

    # Đường nối từ Target tới từng điểm khác
    for i, name in enumerate(names):
        if i == target_idx:
            continue
        is_closest = name == closest_name
        x_pair = [coords_2d[target_idx, 0], coords_2d[i, 0]]
        y_pair = [coords_2d[target_idx, 1], coords_2d[i, 1]]
        fig.add_trace(
            go.Scatter(
                x=x_pair,
                y=y_pair,
                mode="lines",
                line=dict(
                    color="#ef4444" if is_closest else "#94a3b8",
                    width=2.4 if is_closest else 1.4,
                    dash="dash",
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        if show_edge_labels:
            ex, ey = edge_positions[i]
            fig.add_annotation(
                x=ex,
                y=ey,
                text=f"cos={cos_matrix[target_idx, i]:.4f}",
                showarrow=False,
                font=dict(size=11, color="#991b1b" if is_closest else "#334155"),
                bgcolor="rgba(255,255,255,0.92)",
                bordercolor="#fca5a5" if is_closest else "#cbd5e1",
                borderwidth=1,
                borderpad=3,
            )

    # Nhóm điểm: Target, Gần nhất, Còn lại (tự chọn vị trí chữ tránh đè nhau)
    for i, name in enumerate(names):
        is_target = i == target_idx
        is_closest = name == closest_name
        ox, oy, _, _ = point_offsets[i]
        v_pos = "top" if oy >= 0 else "bottom"
        h_pos = "right" if ox >= 0 else "left"
        text_pos = f"{v_pos} {h_pos}"

        if is_target:
            role = "Đối tượng chuẩn (Target)"
            color = "#dc2626"
            symbol = "star"
            size = 20
        elif is_closest:
            role = "Gần nhất (#1)"
            color = "#059669"
            symbol = "circle"
            size = 15
        else:
            role = "Đối tượng khác"
            color = "#2563eb"
            symbol = "circle"
            size = 13

        fig.add_trace(
            go.Scatter(
                x=[coords_2d[i, 0]],
                y=[coords_2d[i, 1]],
                mode="markers+text",
                name=f"{name} ({role})",
                text=[name],
                textposition=text_pos,
                textfont=dict(size=12),
                marker=dict(size=size, color=color, symbol=symbol, line=dict(width=1.5, color="white")),
                hovertemplate=(
                    f"<b>{name}</b><br>"
                    f"Vai trò: {role}<br>"
                    f"PC1: {coords_2d[i, 0]:.4f} | PC2: {coords_2d[i, 1]:.4f}<br>"
                    f"Cosine vs Target: <b>{cos_matrix[target_idx, i]:.4f}</b><br>"
                    f"Euclid vs Target: <b>{euclid_matrix[target_idx, i]:.4f}</b>"
                    "<extra></extra>"
                ),
            )
        )

    x_min, x_max = float(coords_2d[:, 0].min()), float(coords_2d[:, 0].max())
    y_min, y_max = float(coords_2d[:, 1].min()), float(coords_2d[:, 1].max())
    dx_pad = max((x_max - x_min) * 0.30, 0.12)
    dy_pad = max((y_max - y_min) * 0.24, 0.12)

    fig.update_layout(
        title=f"Không gian PCA 2D (Tổng phương sai: {var_2d.sum():.2f}% · tỷ lệ 1:1)",
        xaxis=dict(title=f"PC1 ({var_2d[0]:.2f}%)", range=[x_min - dx_pad, x_max + dx_pad]),
        yaxis=dict(
            title=f"PC2 ({var_2d[1]:.2f}%)" if len(var_2d) > 1 else "PC2 (0.00%)",
            range=[y_min - dy_pad, y_max + dy_pad],
            scaleanchor="x",
            scaleratio=1,
        ),
        height=490,
        margin=dict(l=20, r=20, t=55, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=-0.24, xanchor="center", x=0.5),
    )
    return fig


def build_plotly_pca_3d(
    names: List[str],
    target_idx: int,
    closest_name: str,
    coords_3d: np.ndarray,
    var_3d: np.ndarray,
    cos_matrix: np.ndarray,
    euclid_matrix: np.ndarray,
    show_edge_labels: bool = True,
):
    import plotly.graph_objects as go

    xlim, ylim, zlim, _ = _compute_equal_3d_bounds(coords_3d, pad_ratio=0.22)
    z_floor = zlim[0]
    fig = go.Figure()

    # Đường gióng xuống đáy PC1-PC2 để dễ cảm nhận chiều sâu PC3
    for i in range(len(names)):
        fig.add_trace(
            go.Scatter3d(
                x=[coords_3d[i, 0], coords_3d[i, 0]],
                y=[coords_3d[i, 1], coords_3d[i, 1]],
                z=[z_floor, coords_3d[i, 2]],
                mode="lines",
                line=dict(color="rgba(148,163,184,0.55)", width=2, dash="dot"),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    for i, name in enumerate(names):
        if i == target_idx:
            continue
        is_closest = name == closest_name
        xs = [coords_3d[target_idx, 0], coords_3d[i, 0]]
        ys = [coords_3d[target_idx, 1], coords_3d[i, 1]]
        zs = [coords_3d[target_idx, 2], coords_3d[i, 2]]

        fig.add_trace(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="lines",
                line=dict(
                    color="#ef4444" if is_closest else "#94a3b8",
                    width=5 if is_closest else 3,
                    dash="dash",
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        if show_edge_labels:
            t = 0.45 if is_closest else 0.56
            fig.add_trace(
                go.Scatter3d(
                    x=[float(xs[0] + t * (xs[1] - xs[0]))],
                    y=[float(ys[0] + t * (ys[1] - ys[0]))],
                    z=[float(zs[0] + t * (zs[1] - zs[0]))],
                    mode="text",
                    text=[f"{cos_matrix[target_idx, i]:.4f}"],
                    textfont=dict(size=11, color="#b91c1c" if is_closest else "#475569"),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    for i, name in enumerate(names):
        is_target = i == target_idx
        is_closest = name == closest_name
        if is_target:
            role = "Target"
            color = "#dc2626"
            symbol = "diamond"
            size = 11
        elif is_closest:
            role = "Gần nhất (#1)"
            color = "#059669"
            symbol = "circle"
            size = 9
        else:
            role = "Khác"
            color = "#2563eb"
            symbol = "circle"
            size = 8

        fig.add_trace(
            go.Scatter3d(
                x=[coords_3d[i, 0]],
                y=[coords_3d[i, 1]],
                z=[coords_3d[i, 2]],
                mode="markers+text",
                name=f"{name} ({role})",
                text=[f" {name}"],
                textposition="top center",
                textfont=dict(size=11),
                marker=dict(size=size, color=color, symbol=symbol, line=dict(width=1, color="white")),
                hovertemplate=(
                    f"<b>{name}</b> ({role})<br>"
                    f"PC1: {coords_3d[i, 0]:.4f}<br>"
                    f"PC2: {coords_3d[i, 1]:.4f}<br>"
                    f"PC3: {coords_3d[i, 2]:.4f}<br>"
                    f"Cosine vs Target: <b>{cos_matrix[target_idx, i]:.4f}</b><br>"
                    f"Euclid vs Target: <b>{euclid_matrix[target_idx, i]:.4f}</b>"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=f"Không gian PCA 3D tương tác (Tổng phương sai: {var_3d.sum():.2f}% · tỷ lệ 1:1:1)",
        height=540,
        margin=dict(l=10, r=10, t=55, b=15),
        scene=dict(
            xaxis=dict(title=f"PC1 ({var_3d[0]:.2f}%)", range=list(xlim)),
            yaxis=dict(title=f"PC2 ({var_3d[1]:.2f}%)", range=list(ylim)),
            zaxis=dict(title=f"PC3 ({var_3d[2]:.2f}%)", range=list(zlim)),
            aspectmode="cube",
            camera=dict(
                projection=dict(type="orthographic"),
                eye=dict(x=-1.55, y=-0.62, z=1.48),
            ),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=-0.08, xanchor="center", x=0.5),
    )
    return fig


def build_plotly_variance_chart(var_pct: np.ndarray):
    import plotly.graph_objects as go

    pcs = [f"PC{i + 1}" for i in range(len(var_pct))]
    cumulative = np.cumsum(var_pct)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=pcs,
            y=var_pct,
            name="Phương sai từng thành phần (%)",
            marker_color="#3b82f6",
            text=[f"{v:.2f}%" for v in var_pct],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pcs,
            y=cumulative,
            name="Tích lũy (%)",
            mode="lines+markers+text",
            line=dict(color="#ef4444", width=2.5),
            marker=dict(size=8),
            text=[f"{v:.1f}%" for v in cumulative],
            textposition="top center",
        )
    )
    fig.update_layout(
        title="Tỷ lệ phương sai giữ lại theo từng thành phần chính (Explained Variance)",
        yaxis=dict(title="Phần trăm (%)", range=[0, 114]),
        height=340,
        margin=dict(l=20, r=20, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
    )
    return fig


def build_plotly_vector_profile(
    name_a: str,
    vec_a: np.ndarray,
    name_b: str,
    vec_b: np.ndarray,
    num_dims: int = 64,
):
    import plotly.graph_objects as go

    dims = np.arange(1, num_dims + 1)
    prod = vec_a[:num_dims] * vec_b[:num_dims]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dims,
            y=vec_a[:num_dims],
            mode="lines",
            name=name_a,
            line=dict(color="#dc2626", width=1.9),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dims,
            y=vec_b[:num_dims],
            mode="lines",
            name=name_b,
            line=dict(color="#2563eb", width=1.9),
        )
    )
    fig.add_trace(
        go.Bar(
            x=dims,
            y=prod,
            name="Đóng góp tích vô hướng (uᵢ·vᵢ)",
            marker_color=["rgba(16,185,129,0.55)" if p >= 0 else "rgba(239,68,68,0.45)" for p in prod],
        )
    )
    fig.update_layout(
        title=f"So sánh {num_dims} chiều đầu tiên: '{name_a}' vs '{name_b}'",
        xaxis_title="Chỉ số chiều vector",
        yaxis_title="Giá trị thành phần",
        height=380,
        margin=dict(l=20, r=20, t=52, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.5),
    )
    return fig


# ==============================================================================
# GIAO DIỆN STREAMLIT TỐI ƯU
# ==============================================================================
def run_streamlit_app() -> None:
    import streamlit as st

    configure_matplotlib(headless=True)

    st.set_page_config(
        page_title="Phần 1 · Vector Embedding & Cosine Similarity",
        page_icon="📐",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .hero-card {
            padding: 1.15rem 1.4rem;
            border-radius: 14px;
            border: 1px solid rgba(99, 102, 241, 0.25);
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.08), rgba(14, 165, 233, 0.05));
            margin-bottom: 1.0rem;
        }
        .hero-title {
            font-size: 1.55rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            line-height: 1.25;
        }
        .hero-sub {
            font-size: 0.94rem;
            opacity: 0.85;
            margin: 0;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.7rem;
        }
        .meta-pill {
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            border: 1px solid rgba(100, 116, 139, 0.3);
            background: rgba(148, 163, 184, 0.12);
        }
        .conclusion-banner {
            padding: 0.95rem 1.2rem;
            border-radius: 12px;
            border-left: 5px solid #10b981;
            background: rgba(16, 185, 129, 0.10);
            margin-bottom: 1rem;
        }
        div[data-testid="stMetric"] {
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 12px;
            padding: 0.75rem 0.95rem;
            background: rgba(148, 163, 184, 0.05);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    @st.cache_resource(show_spinner=False)
    def load_st_model(model_name: str, device: str):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(model_name, device=device)

    @st.cache_data(show_spinner=False)
    def encode_with_model_cached(
        names_tuple: Tuple[str, ...],
        model_name: str,
        device: str,
    ) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        model = load_st_model(model_name, device)
        raw_vecs = model.encode(list(names_tuple), normalize_embeddings=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return np.asarray(raw_vecs, dtype=np.float64), elapsed_ms

    @st.cache_data(show_spinner=False)
    def build_report_assets_cached(
        names_tuple: Tuple[str, ...],
        target_name: str,
        embeddings_bytes: bytes,
        shape: Tuple[int, int],
        model_short_name: str,
        mpl_cmap: str,
        show_edge_labels: bool,
    ) -> Dict[str, bytes]:
        names_list = list(names_tuple)
        embeddings_arr = np.frombuffer(embeddings_bytes, dtype=np.float64).reshape(shape)
        metrics = compute_analysis_metrics(names_list, target_name, embeddings_arr)
        df_summary = build_summary_dataframe(names_list, embeddings_arr)

        summary_csv = df_summary.to_csv(index=False).encode("utf-8-sig")
        cos_csv = metrics["df_cos"].round(6).to_csv().encode("utf-8-sig")
        embeddings_json = json.dumps(
            {name: vec.tolist() for name, vec in zip(names_list, embeddings_arr)},
            ensure_ascii=False,
            indent=2,
        ).encode("utf-8")

        fig_hm = render_heatmap_matplotlib(metrics["df_cos"], model_short_name, cmap_name=mpl_cmap)
        hm_png = figure_to_png_bytes(fig_hm, dpi=300)

        coords_2d, var_2d = compute_pca(embeddings_arr, 2)
        fig_2d = render_pca_2d_matplotlib(
            names_list,
            metrics["target_idx"],
            coords_2d,
            var_2d,
            metrics["cos_matrix"],
            show_edge_labels=show_edge_labels,
        )
        pca2d_png = figure_to_png_bytes(fig_2d, dpi=300)

        assets: Dict[str, bytes] = {
            "bang_1_1_summary.csv": summary_csv,
            "cosine_similarity_matrix.csv": cos_csv,
            "embeddings_384d.json": embeddings_json,
            "hinh_1_2_cosine_heatmap.png": hm_png,
            "hinh_1_3_pca_2d.png": pca2d_png,
        }

        if len(names_list) >= 3 and embeddings_arr.shape[1] >= 3:
            coords_3d, var_3d = compute_pca(embeddings_arr, 3)
            fig_3d = render_pca_3d_matplotlib(
                names_list,
                metrics["target_idx"],
                coords_3d,
                var_3d,
                metrics["cos_matrix"],
                show_edge_labels=show_edge_labels,
            )
            assets["hinh_1_4_pca_3d.png"] = figure_to_png_bytes(fig_3d, dpi=300)

        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fname, fbytes in assets.items():
                zf.writestr(fname, fbytes)
        assets["ket_qua_phan_1.zip"] = zip_buf.getvalue()
        return assets

    # Khởi tạo session state cho danh sách văn bản
    if "input_names_text" not in st.session_state:
        st.session_state["input_names_text"] = "\n".join(DEFAULT_NAMES)

    default_device, default_device_label = detect_compute_device()

    # ==========================================================================
    # SIDEBAR ĐIỀU KHIỂN
    # ==========================================================================
    with st.sidebar:
        st.markdown("## ⚙️ Cấu hình thực nghiệm")

        source_mode = st.radio(
            "Nguồn Embedding Vector",
            options=[
                "Sinh trực tiếp (Sentence-Transformers)",
                "Tải file JSON (Taubyte Embedder)",
            ],
            index=0,
        )

        uploaded_json_file = None
        selected_model_name = DEFAULT_MODEL_NAME
        compute_device = default_device

        if source_mode == "Sinh trực tiếp (Sentence-Transformers)":
            preset_label = st.selectbox(
                "Mô hình Embedding",
                options=list(MODEL_PRESETS.keys()),
                index=0,
            )
            if MODEL_PRESETS[preset_label] == "__custom__":
                selected_model_name = st.text_input(
                    "Tên mô hình HuggingFace",
                    value=DEFAULT_MODEL_NAME,
                    help="Ví dụ: sentence-transformers/all-MiniLM-L6-v2",
                ).strip() or DEFAULT_MODEL_NAME
            else:
                selected_model_name = MODEL_PRESETS[preset_label]

            if default_device == "cuda":
                use_gpu = st.toggle(f"Tăng tốc {default_device_label}", value=True)
                compute_device = "cuda" if use_gpu else "cpu"

            st.divider()
            col_lbl, col_rst = st.columns([3, 1.35])
            with col_lbl:
                st.markdown("**Danh sách văn bản (mỗi dòng 1 mục)**")
            with col_rst:
                if st.button("Mặc định", width="stretch", help="Khôi phục 4 họ tên chuẩn của Phần 1"):
                    st.session_state["input_names_text"] = "\n".join(DEFAULT_NAMES)
                    st.rerun()

            raw_text = st.text_area(
                "Danh sách văn bản",
                key="input_names_text",
                height=145,
                label_visibility="collapsed",
                placeholder="Nhập tối thiểu 2 dòng văn bản...",
            )
            # Loại bỏ dòng trống & giữ thứ tự duy nhất
            names: List[str] = []
            seen = set()
            for line in raw_text.splitlines():
                cleaned = line.strip()
                if cleaned and cleaned not in seen:
                    names.append(cleaned)
                    seen.add(cleaned)
        else:
            uploaded_json_file = st.file_uploader(
                "Chọn file JSON vector",
                type=["json"],
                help='Định dạng: {"Phùng Anh Tuấn": [0.01, ...], ...}',
            )
            names = []

    # ==========================================================================
    # TẢI / SINH EMBEDDING
    # ==========================================================================
    raw_norms: Optional[np.ndarray] = None
    elapsed_ms: Optional[float] = None
    source_badge = ""
    model_short_name = selected_model_name.split("/")[-1]

    if source_mode == "Tải file JSON (Taubyte Embedder)":
        if uploaded_json_file is None:
            st.markdown(
                """
                <div class="hero-card">
                    <div class="hero-title">📐 Phần 1: Vector Embedding & Phân tích Độ tương đồng Văn bản</div>
                    <p class="hero-sub">Vui lòng tải file JSON từ thanh bên trái hoặc chuyển sang chế độ sinh trực tiếp bằng Sentence-Transformers.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.info(
                'Định dạng JSON mong đợi: `{"Phùng Anh Tuấn": [float, ...], "Hoàng Minh Tùng": [float, ...], ...}` (tối thiểu 2 văn bản).'
            )
            st.stop()
        try:
            t0 = time.perf_counter()
            raw_payload = json.loads(uploaded_json_file.getvalue().decode("utf-8"))
            names, embeddings, raw_norms = parse_taubyte_json(raw_payload)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            model_short_name = uploaded_json_file.name
            source_badge = f"JSON · {uploaded_json_file.name}"
        except Exception as exc:
            st.error(f"Không thể đọc file JSON: {exc}")
            st.stop()
    else:
        if len(names) < 2:
            st.warning("Vui lòng nhập ít nhất **2 văn bản khác nhau** (mỗi dòng 1 văn bản) ở thanh bên trái để phân tích.")
            st.stop()
        try:
            with st.spinner(f"Đang nạp mô hình `{model_short_name}` và mã hóa {len(names)} văn bản..."):
                embeddings, elapsed_ms = encode_with_model_cached(
                    tuple(names), selected_model_name, compute_device
                )
            source_badge = f"Model · {model_short_name}"
        except Exception as exc:
            st.error(f"Lỗi khi chạy mô hình `{selected_model_name}`: {exc}")
            st.stop()

    # Chọn Target Name & tùy chọn hiển thị theo đúng trình tự trên sidebar
    with st.sidebar:
        default_idx = names.index(DEFAULT_TARGET_NAME) if DEFAULT_TARGET_NAME in names else 0
        target_name = st.selectbox(
            "🎯 Đối tượng chuẩn (Target)",
            options=names,
            index=default_idx,
            help="Văn bản mốc để xếp hạng độ tương đồng và vẽ đường nối PCA.",
        )

        st.divider()
        st.markdown("**Tùy chọn hiển thị**")
        cmap_choice = st.selectbox("Bảng màu Heatmap", options=list(COLORMAP_OPTIONS.keys()), index=0)
        plotly_colorscale, mpl_cmap = COLORMAP_OPTIONS[cmap_choice]
        decimals = st.select_slider("Số chữ số thập phân", options=[3, 4, 5, 6], value=4)
        show_edge_labels = st.checkbox("Hiện nhãn Cosine trên biểu đồ PCA", value=True)

    # ==========================================================================
    # TÍNH TOÁN CHỈ SỐ & PCA
    # ==========================================================================
    metrics = compute_analysis_metrics(names, target_name, embeddings)
    df_summary = build_summary_dataframe(names, embeddings, raw_norms=raw_norms, decimals=6)

    coords_2d, var_2d = compute_pca(embeddings, 2)
    has_3d = len(names) >= 3 and embeddings.shape[1] >= 3
    if has_3d:
        coords_3d, var_3d = compute_pca(embeddings, 3)
        var_for_scree = var_3d
    else:
        coords_3d, var_3d = None, None
        var_for_scree = var_2d

    # ==========================================================================
    # HEADER & TOP METRIC CARDS
    # ==========================================================================
    device_badge = (
        f"{'GPU' if compute_device == 'cuda' else 'CPU'}"
        if source_mode.startswith("Sinh")
        else "File Upload"
    )
    latency_text = f"{elapsed_ms:.1f} ms" if elapsed_ms is not None else "Cached"

    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">📐 Phần 1: Vector Embedding & Phân tích Độ tương đồng Văn bản</div>
            <p class="hero-sub">
                Trực quan hóa ma trận Cosine Similarity, kiểm chứng hệ thức hình học trên vector chuẩn hóa L2 và chiếu giảm chiều PCA 2D / 3D.
            </p>
            <div class="pill-row">
                <span class="meta-pill">🧠 {source_badge}</span>
                <span class="meta-pill">📏 {len(names)} văn bản × {embeddings.shape[1]} chiều</span>
                <span class="meta-pill">⚡ {device_badge} ({latency_text})</span>
                <span class="meta-pill">🎯 Target: {target_name}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric(
            label=f"Gần nhất với '{target_name}'",
            value=str(metrics["closest_name"]),
            delta=f"Cosine = {metrics['closest_cos']:.{decimals}f}",
        )
    with k2:
        st.metric(
            label="Khoảng cách Euclid nhỏ nhất",
            value=f"{metrics['closest_euclid']:.{decimals}f}",
            delta="Từ Target → Hạng #1",
            delta_color="off",
        )
    with k3:
        pca_summary = f"2D: {var_2d.sum():.2f}%"
        pca_delta = f"3D: {var_3d.sum():.2f}%" if has_3d and var_3d is not None else "Cần ≥ 3 mẫu cho 3D"
        st.metric(
            label="Phương sai giữ lại (PCA)",
            value=pca_summary,
            delta=pca_delta,
            delta_color="off",
        )
    with k4:
        err = float(metrics["max_formula_error"])
        st.metric(
            label="Sai số kiểm chứng hệ thức L2",
            value=f"{err:.2e}",
            delta="Khớp chính xác" if err < 1e-5 else "Có độ lệch nhỏ",
        )

    # ==========================================================================
    # CÁC TAB PHÂN TÍCH CHÍNH
    # ==========================================================================
    tab_rank, tab_heat, tab_pca, tab_table, tab_export = st.tabs(
        [
            "🏆 Xếp hạng & Kiểm chứng",
            "🔥 Heatmap Cosine (Hình 1.2)",
            "📊 Không gian PCA 2D & 3D (Hình 1.3 & 1.4)",
            "📋 Bảng 1.1 & Khám phá Vector",
            "💾 Xuất Báo cáo (ZIP / 300 DPI)",
        ]
    )

    # --- TAB 1: XẾP HẠNG & KIỂM CHỨNG ---
    with tab_rank:
        st.markdown(
            f"""
            <div class="conclusion-banner">
                <strong>Kết luận nhanh:</strong> Đối tượng gần nhất với <strong>{target_name}</strong> là
                <strong>{metrics['closest_name']}</strong> với
                <code>Cosine Similarity = {metrics['closest_cos']:.{decimals}f}</code> và
                <code>Khoảng cách Euclid = {metrics['closest_euclid']:.{decimals}f}</code>.
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_chart, col_tbl = st.columns([1.05, 1.15], gap="large")
        with col_chart:
            fig_rank = build_plotly_ranking_bar(metrics["df_ranking"], target_name, decimals=decimals)
            st.plotly_chart(fig_rank, width="stretch")

        with col_tbl:
            st.markdown(f"#### Bảng xếp hạng & kiểm chứng hệ thức với `{target_name}`")
            st.dataframe(
                metrics["df_ranking"],
                width="stretch",
                hide_index=True,
                column_config={
                    "Hạng": st.column_config.NumberColumn("Hạng", format="#%d", width="small"),
                    "Cosine Similarity": st.column_config.ProgressColumn(
                        "Cosine Similarity",
                        min_value=0.0,
                        max_value=1.0,
                        format=f"%.{decimals}f",
                    ),
                    "Khoảng cách Euclid d(A,B)": st.column_config.NumberColumn(format=f"%.{decimals}f"),
                    "Lý thuyết √(2(1-cos))": st.column_config.NumberColumn(format=f"%.{decimals}f"),
                    "Sai số |Δ|": st.column_config.NumberColumn(format="%.2e"),
                },
            )
            with st.expander("📐 Xem hệ thức kiểm chứng cho vector chuẩn hóa L2", expanded=True):
                st.latex(
                    r"\|A\|_2 = \|B\|_2 = 1 \implies d(A, B) = \|A - B\|_2 = \sqrt{2 \cdot \bigl(1 - \text{Cosine}(A, B)\bigr)}"
                )
                st.caption(
                    f"Sai số tuyệt đối lớn nhất trên toàn ma trận {len(names)}×{len(names)} là `{metrics['max_formula_error']:.3e}`, "
                    "khẳng định toàn bộ vector đã được chuẩn hóa đơn vị chính xác."
                )

    # --- TAB 2: HEATMAP COSINE (HÌNH 1.2) ---
    with tab_heat:
        col_hm, col_mat = st.columns([1.25, 1.0], gap="large")
        with col_hm:
            fig_hm = build_plotly_heatmap(
                metrics["df_cos"],
                metrics["df_euclid"],
                colorscale=plotly_colorscale,
                decimals=decimals,
            )
            st.plotly_chart(fig_hm, width="stretch")
        with col_mat:
            st.markdown("#### Ma trận số liệu chi tiết")
            matrix_view = st.segmented_control(
                "Chọn ma trận hiển thị",
                options=["Cosine Similarity", "Khoảng cách Euclid"],
                default="Cosine Similarity",
                required=True,
            )
            active_matrix = metrics["df_cos"] if matrix_view != "Khoảng cách Euclid" else metrics["df_euclid"]
            st.dataframe(
                active_matrix.round(decimals),
                width="stretch",
            )
            st.caption("Di chuột lên từng ô trên biểu đồ nhiệt bên trái để xem đồng thời cả Cosine và Euclid.")

            # Nút tải nhanh Hình 1.2 & CSV
            embeddings_bytes = np.ascontiguousarray(embeddings, dtype=np.float64).tobytes()
            assets_quick = build_report_assets_cached(
                tuple(names),
                target_name,
                embeddings_bytes,
                embeddings.shape,
                model_short_name,
                mpl_cmap,
                show_edge_labels,
            )
            b1, b2 = st.columns(2)
            with b1:
                st.download_button(
                    "🖼️ Tải Hình 1.2 (PNG 300 DPI)",
                    data=assets_quick["hinh_1_2_cosine_heatmap.png"],
                    file_name="hinh_1_2_cosine_heatmap.png",
                    mime="image/png",
                    width="stretch",
                    on_click="ignore",
                )
            with b2:
                st.download_button(
                    "📄 Tải CSV Ma trận Cosine",
                    data=assets_quick["cosine_similarity_matrix.csv"],
                    file_name="cosine_similarity_matrix.csv",
                    mime="text/csv",
                    width="stretch",
                    on_click="ignore",
                )

    # --- TAB 3: PCA 2D & 3D (HÌNH 1.3 & 1.4) ---
    with tab_pca:
        col_2d, col_3d = st.columns(2, gap="large")
        with col_2d:
            fig_2d = build_plotly_pca_2d(
                names,
                metrics["target_idx"],
                str(metrics["closest_name"]),
                coords_2d,
                var_2d,
                metrics["cos_matrix"],
                metrics["euclid_matrix"],
                show_edge_labels=show_edge_labels,
            )
            st.plotly_chart(fig_2d, width="stretch")
        with col_3d:
            if has_3d and coords_3d is not None and var_3d is not None:
                fig_3d = build_plotly_pca_3d(
                    names,
                    metrics["target_idx"],
                    str(metrics["closest_name"]),
                    coords_3d,
                    var_3d,
                    metrics["cos_matrix"],
                    metrics["euclid_matrix"],
                    show_edge_labels=show_edge_labels,
                )
                st.plotly_chart(fig_3d, width="stretch")
                if len(names) <= 4:
                    st.caption(
                        f"Với N = {len(names)} điểm, không gian PCA 3D bảo toàn **{var_3d.sum():.2f}%** phương sai toàn cục. "
                        "Ba trục PC1 : PC2 : PC3 đã được **khóa tỷ lệ 1:1:1** (phép chiếu trực giao) để phản ánh đúng khoảng cách hình học thực tế. Kéo chuột để xoay 360°."
                    )
            else:
                st.info("Cần tối thiểu **3 văn bản** để biểu diễn trên không gian PCA 3D.")

        st.plotly_chart(build_plotly_variance_chart(var_for_scree), width="stretch")

    # --- TAB 4: BẢNG 1.1 & KHÁM PHÁ VECTOR ---
    with tab_table:
        st.markdown("#### Bảng 1.1. Tóm tắt thông số và 5 giá trị đầu tiên của Embedding Vector")
        st.dataframe(
            df_summary,
            width="stretch",
            hide_index=True,
            column_config={
                "STT": st.column_config.NumberColumn(width="small"),
                "Input Length": st.column_config.NumberColumn(width="small"),
                "Số chiều": st.column_config.NumberColumn(width="small"),
                "L2 Norm": st.column_config.NumberColumn(format="%.6f", width="small"),
            },
        )

        st.divider()
        st.markdown("#### 🔬 So sánh cấu trúc từng chiều vector giữa hai đối tượng")
        c_sel1, c_sel2, c_dim = st.columns([1.2, 1.2, 1.4])
        with c_sel1:
            vec_name_a = st.selectbox("Vector A", options=names, index=metrics["target_idx"], key="vec_a")
        with c_sel2:
            other_default = names.index(str(metrics["closest_name"]))
            vec_name_b = st.selectbox("Vector B", options=names, index=other_default, key="vec_b")
        with c_dim:
            max_dims = int(embeddings.shape[1])
            n_show_dims = st.slider(
                "Số chiều hiển thị",
                min_value=min(16, max_dims),
                max_value=max_dims,
                value=min(64, max_dims),
                step=8 if max_dims >= 32 else 1,
            )

        idx_a, idx_b = names.index(vec_name_a), names.index(vec_name_b)
        vec_a, vec_b = embeddings[idx_a], embeddings[idx_b]
        fig_vec = build_plotly_vector_profile(vec_name_a, vec_a, vec_name_b, vec_b, num_dims=n_show_dims)
        st.plotly_chart(fig_vec, width="stretch")

        dot_full = float(np.dot(vec_a, vec_b))
        dot_part = float(np.dot(vec_a[:n_show_dims], vec_b[:n_show_dims]))
        st.caption(
            f"Tổng tích vô hướng trên {n_show_dims}/{max_dims} chiều đầu: `{dot_part:.6f}` · "
            f"Toàn bộ {max_dims} chiều (= Cosine Similarity): `{dot_full:.6f}`."
        )

    # --- TAB 5: XUẤT BÁO CÁO (ZIP / 300 DPI) ---
    with tab_export:
        embeddings_bytes = np.ascontiguousarray(embeddings, dtype=np.float64).tobytes()
        assets = build_report_assets_cached(
            tuple(names),
            target_name,
            embeddings_bytes,
            embeddings.shape,
            model_short_name,
            mpl_cmap,
            show_edge_labels,
        )

        st.markdown("#### 📦 Tải trọn bộ kết quả cho tiểu luận (CSV + JSON + 3 Hình PNG 300 DPI)")
        st.download_button(
            "⬇️ Tải toàn bộ gói kết quả (.zip)",
            data=assets["ket_qua_phan_1.zip"],
            file_name="ket_qua_phan_1.zip",
            mime="application/zip",
            type="primary",
            on_click="ignore",
        )

        st.divider()
        e1, e2, e3 = st.columns(3)
        with e1:
            st.markdown("**Bảng dữ liệu & Vector**")
            st.download_button(
                "📄 bang_1_1_summary.csv",
                data=assets["bang_1_1_summary.csv"],
                file_name="bang_1_1_summary.csv",
                mime="text/csv",
                width="stretch",
                on_click="ignore",
            )
            st.download_button(
                "📄 cosine_similarity_matrix.csv",
                data=assets["cosine_similarity_matrix.csv"],
                file_name="cosine_similarity_matrix.csv",
                mime="text/csv",
                width="stretch",
                on_click="ignore",
            )
            st.download_button(
                "🧾 embeddings_384d.json",
                data=assets["embeddings_384d.json"],
                file_name="embeddings_384d.json",
                mime="application/json",
                width="stretch",
                on_click="ignore",
            )
        with e2:
            st.markdown("**Hình 1.2 & Hình 1.3 (300 DPI)**")
            st.download_button(
                "🖼️ hinh_1_2_cosine_heatmap.png",
                data=assets["hinh_1_2_cosine_heatmap.png"],
                file_name="hinh_1_2_cosine_heatmap.png",
                mime="image/png",
                width="stretch",
                on_click="ignore",
            )
            st.download_button(
                "🖼️ hinh_1_3_pca_2d.png",
                data=assets["hinh_1_3_pca_2d.png"],
                file_name="hinh_1_3_pca_2d.png",
                mime="image/png",
                width="stretch",
                on_click="ignore",
            )
        with e3:
            st.markdown("**Hình 1.4 (300 DPI)**")
            if "hinh_1_4_pca_3d.png" in assets:
                st.download_button(
                    "🖼️ hinh_1_4_pca_3d.png",
                    data=assets["hinh_1_4_pca_3d.png"],
                    file_name="hinh_1_4_pca_3d.png",
                    mime="image/png",
                    width="stretch",
                    on_click="ignore",
                )
            else:
                st.caption("Cần tối thiểu 3 văn bản để xuất Hình 1.4 (PCA 3D).")

        with st.expander("👁️ Xem trước bản in 300 DPI (Matplotlib chuẩn tiểu luận)"):
            p1, p2, p3 = st.columns(3)
            with p1:
                st.image(assets["hinh_1_2_cosine_heatmap.png"], caption="Hình 1.2 · Cosine Heatmap (300 DPI)", width="stretch")
            with p2:
                st.image(assets["hinh_1_3_pca_2d.png"], caption="Hình 1.3 · PCA 2D (300 DPI)", width="stretch")
            with p3:
                if "hinh_1_4_pca_3d.png" in assets:
                    st.image(assets["hinh_1_4_pca_3d.png"], caption="Hình 1.4 · PCA 3D (300 DPI)", width="stretch")


# ==============================================================================
# CHẾ ĐỘ CLI (TƯƠNG THÍCH NGƯỢC VỚI SCRIPT GỐC)
# ==============================================================================
def parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phần 1: Vector Embedding, Cosine Similarity và Trực quan hóa PCA 2D/3D."
    )
    parser.add_argument(
        "--taubyte-json",
        type=str,
        default="taubyte_embeddings.json",
        help="Đường dẫn tới file JSON vector xuất từ Taubyte Embedder (tùy chọn).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help="Tên mô hình Sentence-Transformers (mặc định: all-MiniLM-L6-v2).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output_part1",
        help="Thư mục lưu bảng CSV, JSON vector và 3 biểu đồ PNG.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Chỉ lưu biểu đồ ra file PNG, không bật cửa sổ hiển thị Matplotlib.",
    )
    args, _ = parser.parse_known_args()
    return args


def run_cli() -> None:
    args = parse_cli_args()
    os.makedirs(args.output_dir, exist_ok=True)
    configure_matplotlib(headless=args.no_show)

    names = list(DEFAULT_NAMES)
    if args.taubyte_json and os.path.exists(args.taubyte_json):
        print(f"[INFO] Nạp embedding vector từ file Taubyte: {args.taubyte_json}")
        with open(args.taubyte_json, "r", encoding="utf-8") as f:
            names, embeddings, _ = parse_taubyte_json(json.load(f), filter_names=names)
    else:
        device, device_label = detect_compute_device()
        print(f"[INFO] Không tìm thấy '{args.taubyte_json}'. Đang sinh vector bằng {args.model} ({device_label})...")
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(args.model, device=device)
        embeddings = np.asarray(model.encode(names, normalize_embeddings=True), dtype=np.float64)
        export_path = os.path.join(args.output_dir, "embeddings_384d.json")
        with open(export_path, "w", encoding="utf-8") as f:
            json.dump({n: v.tolist() for n, v in zip(names, embeddings)}, f, ensure_ascii=False, indent=2)
        print(f"[INFO] Đã lưu toàn bộ vector tại: {export_path}")

    df_summary = build_summary_dataframe(names, embeddings)
    summary_csv = os.path.join(args.output_dir, "bang_1_1_summary.csv")
    df_summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    print("\n=== BẢNG 1.1. TÓM TẮT EMBEDDING VECTOR ===")
    print(df_summary.to_string(index=False))

    metrics = compute_analysis_metrics(names, DEFAULT_TARGET_NAME, embeddings)
    cos_csv = os.path.join(args.output_dir, "cosine_similarity_matrix.csv")
    metrics["df_cos"].round(6).to_csv(cos_csv, encoding="utf-8-sig")
    print("\n=== MA TRẬN COSINE SIMILARITY ===")
    print(metrics["df_cos"].round(4))
    print(f"\n=== XẾP HẠNG ĐỘ TƯƠNG ĐỒNG VỚI '{DEFAULT_TARGET_NAME}' ===")
    print(metrics["df_ranking"].to_string(index=False))
    print(f"=> Tên gần nhất: {metrics['closest_name']} (Cosine = {metrics['closest_cos']:.4f})")

    import matplotlib.pyplot as plt

    short_model = args.model.split("/")[-1]
    fig_hm = render_heatmap_matplotlib(metrics["df_cos"], short_model)
    fig_hm.savefig(os.path.join(args.output_dir, "hinh_1_2_cosine_heatmap.png"), dpi=300, bbox_inches="tight")
    if not args.no_show:
        plt.show()
    plt.close(fig_hm)

    coords_2d, var_2d = compute_pca(embeddings, 2)
    fig_2d = render_pca_2d_matplotlib(names, metrics["target_idx"], coords_2d, var_2d, metrics["cos_matrix"])
    fig_2d.savefig(os.path.join(args.output_dir, "hinh_1_3_pca_2d.png"), dpi=300, bbox_inches="tight")
    if not args.no_show:
        plt.show()
    plt.close(fig_2d)

    if len(names) >= 3:
        coords_3d, var_3d = compute_pca(embeddings, 3)
        fig_3d = render_pca_3d_matplotlib(names, metrics["target_idx"], coords_3d, var_3d, metrics["cos_matrix"])
        fig_3d.savefig(os.path.join(args.output_dir, "hinh_1_4_pca_3d.png"), dpi=300, bbox_inches="tight")
        if not args.no_show:
            plt.show()
        plt.close(fig_3d)

    print(f"\n[DONE] Hoàn tất toàn bộ quy trình Phần 1. Kết quả được lưu tại: {args.output_dir}/")


if __name__ == "__main__":
    if is_running_in_streamlit():
        run_streamlit_app()
    else:
        run_cli()
