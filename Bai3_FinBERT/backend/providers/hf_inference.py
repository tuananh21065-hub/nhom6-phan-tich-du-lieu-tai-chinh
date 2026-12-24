from __future__ import annotations

from typing import Any

import httpx

from backend.config import HF_ENDPOINT, HF_PROVIDER, MODEL_ID


LABELS = ("positive", "negative", "neutral")


class InferenceProviderError(Exception):
    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class HuggingFaceFinBERT:
    """Single-headline adapter for the documented HF text-classification API."""

    provider_name = HF_PROVIDER
    request_mode = "one headline per HTTP request"

    def __init__(self, client: httpx.AsyncClient, token: str | None) -> None:
        self.client = client
        self.token = token

    @property
    def device_name(self) -> None:
        return None

    async def classify(self, text: str) -> dict[str, float]:
        if not self.token:
            raise InferenceProviderError(
                "Thiếu HF_TOKEN. Hãy cấu hình token Hugging Face có quyền Inference Providers.",
                status_code=424,
            )

        try:
            response = await self.client.post(
                HF_ENDPOINT,
                headers={"Authorization": f"Bearer {self.token}"},
                json={
                    "inputs": text,
                    "parameters": {
                        "top_k": 3,
                        "function_to_apply": "softmax",
                    },
                },
            )
        except httpx.TimeoutException as exc:
            raise InferenceProviderError("Hugging Face Inference API timed out.", 504) from exc
        except httpx.RequestError as exc:
            raise InferenceProviderError("Không kết nối được Hugging Face Inference API.", 502) from exc

        if response.status_code >= 400:
            message = {
                401: "HF_TOKEN không hợp lệ hoặc thiếu quyền Inference Providers.",
                403: "Hugging Face từ chối quyền truy cập model/provider.",
                404: "Không tìm thấy model hoặc route HF Inference API.",
                429: "Hugging Face Inference API đã giới hạn tốc độ request.",
                503: "Model/provider Hugging Face hiện chưa sẵn sàng.",
            }.get(response.status_code, f"Hugging Face Inference API trả HTTP {response.status_code}.")
            raise InferenceProviderError(message, response.status_code)

        try:
            payload: Any = response.json()
        except ValueError as exc:
            raise InferenceProviderError("Hugging Face trả về JSON không hợp lệ.") from exc

        if isinstance(payload, dict) and payload.get("error"):
            raise InferenceProviderError("Hugging Face Inference API báo lỗi model/provider.")
        if not isinstance(payload, list):
            raise InferenceProviderError("Phản hồi text-classification không đúng schema mảng.")

        scores: dict[str, float] = {}
        for row in payload:
            if not isinstance(row, dict):
                continue
            label = str(row.get("label", "")).strip().lower()
            if label not in LABELS:
                continue
            try:
                score = float(row["score"])
            except (KeyError, TypeError, ValueError):
                continue
            scores[label] = score

        if set(scores) != set(LABELS):
            raise InferenceProviderError(
                "Hugging Face không trả đủ ba nhãn Positive, Negative và Neutral."
            )
        if any(value < 0.0 or value > 1.0 for value in scores.values()):
            raise InferenceProviderError("Điểm sentiment trả về nằm ngoài khoảng xác suất [0, 1].")
        if abs(sum(scores.values()) - 1.0) > 0.02:
            raise InferenceProviderError("Ba xác suất softmax trả về không có tổng xấp xỉ 1.")

        return scores
