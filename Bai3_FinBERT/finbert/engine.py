"""Modern GPU-accelerated FinBERT inference engine & financial signal analytics."""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import math
import os
import threading
import time
import warnings
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore", message=".*pynvml.*")

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification

from finbert.finbert import get_tokenizer, split_sentences
from finbert.keywords import compress_to_token_budget, extract_financial_keywords
from finbert.vietnamese import DEFAULT_VN_TRANSLATOR, is_vietnamese

logger = logging.getLogger(__name__)

# Official ProsusAI/finbert SHA-256 checksums on Hugging Face Hub
OFFICIAL_FINBERT_SHA256 = {
    "model.safetensors": "e5897858ff819aad7629b96ce521ae5477952d03634ef5dd30ed2d76357a9f00",
    "pytorch_model.bin": "e15a7b5738df7f17553399b6d94c6e2ff69c89245d066e8e5d183f5803a554e3",
}


def score_to_market_gauge(sentiment_score: float) -> Dict[str, Any]:
    """Map sentiment score [-1, +1] to a 0-100 Market Sentiment Gauge & bias signal."""
    clamped = max(-1.0, min(1.0, float(sentiment_score)))
    gauge = round((clamped + 1.0) * 50.0, 1)

    if gauge >= 75:
        zone = "Strong Bullish"
        zone_vi = "Tích cực mạnh"
        signal = "Bullish Momentum"
        color = "#10b981"
    elif gauge >= 58:
        zone = "Bullish"
        zone_vi = "Tích cực"
        signal = "Constructive / Accumulate Bias"
        color = "#34d399"
    elif gauge > 42:
        zone = "Neutral"
        zone_vi = "Trung lập"
        signal = "Neutral / Wait for Catalyst"
        color = "#94a3b8"
    elif gauge > 25:
        zone = "Bearish"
        zone_vi = "Tiêu cực"
        signal = "Cautious / Defensive"
        color = "#f97316"
    else:
        zone = "Strong Bearish"
        zone_vi = "Tiêu cực mạnh"
        signal = "Risk-Off / High Downside Pressure"
        color = "#ef4444"

    return {
        "gauge": gauge,
        "zone": zone,
        "zone_vi": zone_vi,
        "signal_bias": signal,
        "color": color,
    }


def compute_dispersion_metrics(scores: Sequence[float]) -> Dict[str, Any]:
    """Measure sentiment dispersion (headline disagreement / event volatility risk)."""
    if not scores:
        return {"std_dev": 0.0, "risk_level": "Low", "risk_level_vi": "Thấp"}

    arr = np.asarray(scores, dtype=np.float64)
    std = float(np.std(arr)) if len(arr) > 1 else 0.0

    if std >= 0.55:
        level, level_vi = "High", "Cao (Tin tức phân hóa mạnh)"
    elif std >= 0.30:
        level, level_vi = "Moderate", "Trung bình"
    else:
        level, level_vi = "Low", "Thấp (Đồng thuận cao)"

    return {
        "std_dev": round(std, 4),
        "risk_level": level,
        "risk_level_vi": level_vi,
    }


def time_decay_weight(age_hours: Optional[float], half_life_hours: float = 24.0) -> float:
    """Exponential recency weight w(t) = exp(-ln(2) * age / half_life)."""
    if age_hours is None or age_hours < 0:
        return 1.0
    hl = max(1.0, float(half_life_hours))
    return float(math.exp(-math.log(2.0) * (float(age_hours) / hl)))


def extract_text_from_file(filename: str, raw_bytes: bytes) -> str:
    """Extract readable text from .txt, .csv, .md, or .pdf financial documents."""
    ext = os.path.splitext(filename.lower())[1]

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = []
        for page in reader.pages:
            content = page.extract_text() or ""
            if content.strip():
                pages.append(content.strip())
        return "\n".join(pages)

    decoded = raw_bytes.decode("utf-8-sig", errors="replace")

    if ext == ".csv":
        reader = csv.DictReader(io.StringIO(decoded))
        if reader.fieldnames:
            text_col = next(
                (
                    c
                    for c in reader.fieldnames
                    if c.strip().lower() in {"text", "sentence", "headline", "title", "content", "news"}
                ),
                reader.fieldnames[0],
            )
            lines = [str(row.get(text_col, "")).strip() for row in reader if row.get(text_col)]
            return "\n".join(lines)
        return decoded

    return decoded


class FinBERTService:
    """Thread-safe, GPU-accelerated, cached FinBERT sentiment analysis engine."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device_preference: Optional[str] = None,
        use_fp16: Optional[bool] = None,
        batch_size: Optional[int] = None,
        max_length: Optional[int] = None,
        cache_size: int = 2048,
    ):
        self.model_path = model_path or os.environ.get("MODEL_PATH", "ProsusAI/finbert")
        pref = (device_preference or os.environ.get("FINBERT_DEVICE", "auto")).lower()

        if pref == "cpu":
            self.device = torch.device("cpu")
        elif pref == "cuda":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        fp16_env = os.environ.get("FINBERT_FP16", "true").lower() in {"1", "true", "yes"}
        self.use_fp16 = (fp16_env if use_fp16 is None else bool(use_fp16)) and (
            self.device.type == "cuda"
        )
        self.batch_size = int(batch_size or os.environ.get("FINBERT_BATCH_SIZE", "32"))
        self.max_length = min(512, int(max_length or os.environ.get("FINBERT_MAX_LENGTH", "256")))

        self.device_name = (
            torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        )

        self._lock = threading.Lock()
        self._cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._cache_size = cache_size
        self._stats = {
            "requests": 0,
            "texts_scored": 0,
            "cache_hits": 0,
            "total_inference_ms": 0.0,
            "started_at": time.time(),
        }

        t0 = time.perf_counter()
        self.tokenizer = get_tokenizer(self.model_path)
        self.model = self._load_model(self.model_path)
        self.model.to(self.device).eval()

        id2label = getattr(self.model.config, "id2label", None) or {
            0: "positive",
            1: "negative",
            2: "neutral",
        }
        self.label_dict = {int(k): str(v).lower() for k, v in id2label.items()}
        self.pos_idx = next((k for k, v in self.label_dict.items() if v == "positive"), 0)
        self.neg_idx = next((k for k, v in self.label_dict.items() if v == "negative"), 1)
        self.neu_idx = next((k for k, v in self.label_dict.items() if v == "neutral"), 2)

        self._warmup()
        self.load_seconds = round(time.perf_counter() - t0, 2)
        self.integrity = self._verify_model_integrity()

        logger.info(
            "FinBERTService ready | model=%s | device=%s (%s) | fp16=%s | load=%.2fs | verified=%s",
            self.model_path,
            self.device,
            self.device_name,
            self.use_fp16,
            self.load_seconds,
            self.integrity["verified"],
        )

    def _load_model(self, model_path: str):
        """Load model from local cache first for fast offline-capable startup."""
        try:
            return AutoModelForSequenceClassification.from_pretrained(
                model_path, num_labels=3, local_files_only=True
            )
        except Exception:
            logger.info("Model '%s' not fully in local cache; fetching from Hugging Face Hub...", model_path)
            return AutoModelForSequenceClassification.from_pretrained(
                model_path, num_labels=3
            )

    def _warmup(self):
        """Run a tiny warmup forward pass so first API call has minimal latency."""
        try:
            encoded = self.tokenizer(
                ["Market warmup."],
                padding=True,
                truncation=True,
                max_length=32,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with torch.inference_mode():
                with torch.amp.autocast("cuda", enabled=self.use_fp16, dtype=torch.float16):
                    _ = self.model(**encoded)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
        except Exception as exc:
            logger.warning("Warmup skipped: %s", exc)

    def _verify_model_integrity(self) -> Dict[str, Any]:
        """Compute SHA-256 of cached model weights and verify against official HF ProsusAI/finbert."""
        info: Dict[str, Any] = {
            "model_id": self.model_path,
            "file": None,
            "sha256": None,
            "verified": False,
        }
        try:
            from huggingface_hub import try_to_load_from_cache

            for fname, expected in OFFICIAL_FINBERT_SHA256.items():
                cached_path = try_to_load_from_cache(self.model_path, fname)
                if isinstance(cached_path, str) and os.path.isfile(cached_path):
                    sha = hashlib.sha256()
                    with open(cached_path, "rb") as f:
                        while chunk := f.read(1 << 20):
                            sha.update(chunk)
                    digest = sha.hexdigest()
                    info["file"] = fname
                    info["sha256"] = digest
                    info["verified"] = digest.lower() == expected.lower()
                    return info
        except Exception as exc:
            logger.debug("Integrity check skipped: %s", exc)
        return info

    def _cache_get(self, key: str) -> Optional[Dict[str, Any]]:
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        return None

    def _cache_set(self, key: str, value: Dict[str, Any]):
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

    def score_texts(
        self,
        texts: Sequence[str],
        max_length: Optional[int] = None,
        batch_size: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Score a list of texts/sentences with LRU caching and GPU FP16 batching."""
        cleaned = [str(t).strip() for t in texts if t and str(t).strip()]
        if not cleaned:
            return []

        max_len = min(512, int(max_length or self.max_length))
        bs = max(1, int(batch_size or self.batch_size))

        results: List[Optional[Dict[str, Any]]] = [None] * len(cleaned)
        uncached_indices: List[int] = []
        uncached_texts: List[str] = []

        for idx, item in enumerate(cleaned):
            cache_key = f"{max_len}::{item}"
            cached = self._cache_get(cache_key)
            if cached is not None:
                results[idx] = dict(cached)
                self._stats["cache_hits"] += 1
            else:
                uncached_indices.append(idx)
                uncached_texts.append(item)

        if uncached_texts:
            t0 = time.perf_counter()
            with self._lock:
                with torch.inference_mode():
                    for start in range(0, len(uncached_texts), bs):
                        chunk = uncached_texts[start : start + bs]
                        chunk_indices = uncached_indices[start : start + bs]

                        encoded = self.tokenizer(
                            chunk,
                            padding=True,
                            truncation=True,
                            max_length=max_len,
                            return_tensors="pt",
                        )
                        encoded = {k: v.to(self.device) for k, v in encoded.items()}

                        with torch.amp.autocast(
                            "cuda", enabled=self.use_fp16, dtype=torch.float16
                        ):
                            logits = self.model(**encoded).logits

                        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()

                        for out_idx, sentence, prob_vec in zip(chunk_indices, chunk, probs):
                            p_pos = float(prob_vec[self.pos_idx])
                            p_neg = float(prob_vec[self.neg_idx])
                            p_neu = float(prob_vec[self.neu_idx])
                            pred_idx = int(np.argmax(prob_vec))
                            score = p_pos - p_neg
                            record = {
                                "sentence": sentence,
                                "logit": [round(p_pos, 6), round(p_neg, 6), round(p_neu, 6)],
                                "probabilities": {
                                    "positive": round(p_pos, 6),
                                    "negative": round(p_neg, 6),
                                    "neutral": round(p_neu, 6),
                                },
                                "prediction": self.label_dict.get(pred_idx, "neutral"),
                                "confidence": round(float(np.max(prob_vec)), 6),
                                "sentiment_score": round(score, 6),
                            }
                            self._cache_set(f"{max_len}::{sentence}", record)
                            results[out_idx] = dict(record)

                if self.device.type == "cuda":
                    torch.cuda.synchronize()

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._stats["total_inference_ms"] += elapsed_ms
            self._stats["texts_scored"] += len(uncached_texts)

        self._stats["requests"] += 1
        return [r for r in results if r is not None]

    def analyze_text(
        self,
        text: str,
        max_length: Optional[int] = None,
        mode: str = "keyword_focus",
        max_tokens: int = 512,
        auto_translate: bool = True,
    ) -> Dict[str, Any]:
        """Full document/paragraph analysis with Vietnamese auto-translation, financial keyword catching
        & <=512 token distillation.
        """
        t0 = time.perf_counter()
        valid_modes = {"keyword_focus", "keyword_only", "head_tail", "full_sentences"}
        active_mode = mode if mode in valid_modes else "keyword_focus"
        budget = max(32, min(512, int(max_tokens or 512)))

        # Auto-detect Vietnamese prose and translate Vi -> En (with VN financial glossary) before FinBERT
        translation_info: Dict[str, Any] = {
            "was_translated": False,
            "source_language": "en",
            "target_language": "en",
            "vn_idioms_matched": [],
            "translated_text": None,
        }
        working_text = text or ""
        if auto_translate and working_text.strip() and is_vietnamese(working_text):
            tr = DEFAULT_VN_TRANSLATOR.translate_vi_to_en(working_text)
            if tr["was_translated"] and tr["translated"].strip():
                working_text = tr["translated"]
                translation_info = {
                    "was_translated": True,
                    "source_language": "vi",
                    "target_language": "en",
                    "vn_idioms_matched": tr["vn_idioms_matched"],
                    "translated_text": working_text,
                }

        sentences = split_sentences(working_text)
        if not sentences:
            return {
                "mode": active_mode,
                "translation": translation_info,
                "summary": {
                    "sentence_count": 0,
                    "prediction": "neutral",
                    "sentiment_score": 0.0,
                    "sentence_avg_score": 0.0,
                    "distilled_score": 0.0,
                    "confidence": 0.0,
                    "probabilities": {"positive": 0.0, "negative": 0.0, "neutral": 1.0},
                    "counts": {"positive": 0, "negative": 0, "neutral": 0},
                    **score_to_market_gauge(0.0),
                    "dispersion": compute_dispersion_metrics([]),
                },
                "keyword_verdict": None,
                "token_budget": {
                    "strategy": active_mode,
                    "max_tokens": budget,
                    "original_words": 0,
                    "original_tokens": 0,
                    "compressed_words": 0,
                    "compressed_tokens": 0,
                    "was_compressed": False,
                    "retention_pct": 100.0,
                },
                "keywords": extract_financial_keywords(""),
                "distilled_text": "",
                "dropped_sentences": 0,
                "sentences": [],
                "latency_ms": 0.0,
            }

        compression_strategy = "keyword_focus" if active_mode == "full_sentences" else active_mode
        compressed = compress_to_token_budget(
            working_text, self.tokenizer, max_tokens=budget, strategy=compression_strategy
        )
        distilled_text = compressed["distilled_text"]
        selected_set = set(compressed["selected_sentences"])

        # 1. Run direct holistic <=512-token FinBERT inference on the keyword-distilled text
        distilled_scored_list = (
            self.score_texts([distilled_text], max_length=budget) if distilled_text else []
        )
        distilled_item = distilled_scored_list[0] if distilled_scored_list else None

        keyword_verdict = None
        if distilled_item is not None:
            keyword_verdict = {
                "prediction": distilled_item["prediction"],
                "sentiment_score": round(distilled_item["sentiment_score"], 4),
                "confidence": round(distilled_item["confidence"], 4),
                "probabilities": distilled_item["probabilities"],
                **score_to_market_gauge(distilled_item["sentiment_score"]),
            }

        # 2. Score sentences individually for granular evidence & dispersion
        scored = self.score_texts(sentences, max_length=max_length or min(budget, 256))
        for s in scored:
            s["selected_for_512"] = s["sentence"] in selected_set

        scores = [s["sentiment_score"] for s in scored]
        confs = [s["confidence"] for s in scored]
        weights = np.array([max(0.15, c) for c in confs], dtype=np.float64)
        sent_avg_score = float(np.average(scores, weights=weights))

        counts = {
            "positive": sum(1 for s in scored if s["prediction"] == "positive"),
            "negative": sum(1 for s in scored if s["prediction"] == "negative"),
            "neutral": sum(1 for s in scored if s["prediction"] == "neutral"),
        }

        # Choose primary headline score according to selected mode
        if active_mode in {"keyword_focus", "keyword_only", "head_tail"} and keyword_verdict is not None:
            primary_score = keyword_verdict["sentiment_score"]
            primary_pred = keyword_verdict["prediction"]
            primary_conf = keyword_verdict["confidence"]
            primary_probs = keyword_verdict["probabilities"]
        else:
            primary_score = round(sent_avg_score, 4)
            primary_pred = (
                "positive"
                if sent_avg_score >= 0.12
                else ("negative" if sent_avg_score <= -0.12 else "neutral")
            )
            primary_conf = round(float(np.mean(confs)), 4)
            primary_probs = {
                "positive": round(float(np.mean([s["probabilities"]["positive"] for s in scored])), 4),
                "negative": round(float(np.mean([s["probabilities"]["negative"] for s in scored])), 4),
                "neutral": round(float(np.mean([s["probabilities"]["neutral"] for s in scored])), 4),
            }

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "mode": active_mode,
            "translation": translation_info,
            "summary": {
                "sentence_count": len(scored),
                "selected_sentence_count": len(compressed["selected_sentences"]),
                "prediction": primary_pred,
                "sentiment_score": round(primary_score, 4),
                "sentence_avg_score": round(sent_avg_score, 4),
                "distilled_score": keyword_verdict["sentiment_score"] if keyword_verdict else round(sent_avg_score, 4),
                "confidence": primary_conf,
                "probabilities": primary_probs,
                "counts": counts,
                **score_to_market_gauge(primary_score),
                "dispersion": compute_dispersion_metrics(scores),
            },
            "keyword_verdict": keyword_verdict,
            "token_budget": compressed["token_budget"],
            "keywords": compressed["keywords"],
            "distilled_text": distilled_text,
            "dropped_sentences": compressed["dropped_sentences"],
            "sentences": scored,
            "latency_ms": latency_ms,
        }

    def legacy_predict_records(self, text: str) -> List[Dict[str, Any]]:
        """Exact backward-compatible response format for original `POST /` callers (auto-handles Vi)."""
        working = text
        if working and is_vietnamese(working):
            tr = DEFAULT_VN_TRANSLATOR.translate_vi_to_en(working)
            if tr["was_translated"] and tr["translated"].strip():
                working = tr["translated"]
        sentences = split_sentences(working)
        scored = self.score_texts(sentences)
        return [
            {
                "sentence": s["sentence"],
                "logit": s["logit"],
                "prediction": s["prediction"],
                "sentiment_score": s["sentiment_score"],
            }
            for s in scored
        ]

    def health(self) -> Dict[str, Any]:
        """Return system telemetry and model integrity status."""
        avg_ms = (
            self._stats["total_inference_ms"] / max(1, self._stats["texts_scored"])
            if self._stats["texts_scored"]
            else 0.0
        )
        vram = None
        if self.device.type == "cuda":
            try:
                allocated = torch.cuda.memory_allocated(0) / (1024**2)
                total = torch.cuda.get_device_properties(0).total_memory / (1024**2)
                vram = {
                    "allocated_mb": round(allocated, 1),
                    "total_mb": round(total, 1),
                }
            except Exception:
                vram = None

        return {
            "status": "ok",
            "model": self.model_path,
            "device": str(self.device),
            "device_name": self.device_name,
            "fp16": self.use_fp16,
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "load_seconds": self.load_seconds,
            "vram": vram,
            "integrity": self.integrity,
            "stats": {
                "requests": self._stats["requests"],
                "texts_scored": self._stats["texts_scored"],
                "cache_hits": self._stats["cache_hits"],
                "cache_entries": len(self._cache),
                "avg_ms_per_text": round(avg_ms, 2),
                "uptime_seconds": round(time.time() - self._stats["started_at"], 1),
            },
        }
