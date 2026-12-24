"""Financial keyword catcher & 512-token context-preserving compressor for FinBERT.

Solves BERT's hard 512-token limit on long financial articles / earnings releases (600+ words)
by detecting high-signal financial keywords, quantitative metrics, and negation modifiers,
then compressing the text into an exact <=512 WordPiece token budget without losing polarity.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

from finbert.finbert import split_sentences

_HF_TOK_LOGGER = logging.getLogger("transformers.tokenization_utils_base")

# High-signal financial sentiment & market catalyst lexicon (Loughran-McDonald + 2026 markets)
BULLISH_KEYWORDS = {
    "surge", "surged", "surging", "soar", "soared", "soaring", "rally", "rallied", "rallying",
    "jump", "jumped", "jumping", "climb", "climbed", "gain", "gained", "gains", "rise", "rose",
    "rising", "beat", "beats", "beating", "exceed", "exceeded", "exceeding", "outperform",
    "outperformed", "outperforming", "upgrade", "upgraded", "upgrades", "bullish", "optimistic",
    "optimism", "record", "all-time", "breakthrough", "growth", "growing", "expand", "expanded",
    "expansion", "accelerate", "accelerated", "accelerating", "strong", "stronger", "strongest",
    "robust", "resilient", "profit", "profitable", "profitability", "earnings", "upside",
    "positive", "rebound", "rebounded", "recovery", "recovering", "boost", "boosted", "boosting",
    "raise", "raised", "raising", "higher", "improved", "improving", "improvement", "dividend",
    "buyback", "repurchase", "approval", "approved", "partnership", "contract", "deal", "won",
    "winning", "leadership", "demand", "momentum", "boom", "booming", "tailwind", "tailwinds",
    "favorable", "overweight", "accumulate", "breakout", "inflows", "surplus", "efficiency",
    "innovation", "backlog", "upswing", "turnaround", "beat-and-raise",
}

BEARISH_KEYWORDS = {
    "plunge", "plunged", "plunging", "crash", "crashed", "crashing", "slump", "slumped",
    "tumble", "tumbled", "drop", "dropped", "dropping", "fall", "fell", "falling", "decline",
    "declined", "declining", "slide", "slid", "sliding", "sink", "sank", "miss", "missed",
    "missing", "shortfall", "loss", "losses", "losing", "downgrade", "downgraded", "downgrades",
    "bearish", "pessimistic", "warning", "warned", "warnings", "cut", "cuts", "cutting", "slash",
    "slashed", "layoff", "layoffs", "restructuring", "bankruptcy", "insolvency", "default",
    "defaults", "debt", "deficit", "recession", "stagflation", "inflation", "tariff", "tariffs",
    "sanction", "sanctions", "lawsuit", "litigation", "investigation", "probe", "fine", "penalty",
    "recall", "delay", "delayed", "delays", "disruption", "shortage", "weak", "weaker", "weakest",
    "weakening", "slowdown", "slowing", "contraction", "pressure", "headwind", "headwinds",
    "risk", "risks", "volatile", "volatility", "uncertainty", "uncertain", "selloff", "sell-off",
    "outflows", "downturn", "impairment", "writedown", "write-down", "underperform",
    "underweight", "negative", "adverse", "deteriorate", "deteriorating", "lower", "lowered",
    "squeeze", "compressed", "compression", "bubble", "overvalued", "fraud", "scandal", "breach",
    "halt", "halted", "suspend", "suspended", "geopolitical", "conflict",
}

CATALYST_KEYWORDS = {
    "revenue", "revenues", "sales", "margin", "margins", "ebitda", "eps", "guidance", "outlook",
    "forecast", "estimates", "consensus", "quarter", "quarterly", "annual", "fiscal", "guidance",
    "fed", "federal", "fomc", "cpi", "ppi", "gdp", "yield", "yields", "treasury", "rates",
    "interest", "central", "bank", "ecb", "boj", "ipo", "merger", "acquisition", "m&a", "spinoff",
    "spin-off", "valuation", "market", "stock", "shares", "equity", "equities", "bond", "bonds",
    "crypto", "bitcoin", "ethereum", "etf", "ai", "semiconductor", "chips", "cloud", "datacenter",
    "data-center", "oil", "gold", "commodity", "forex", "usd", "vnd", "vn-index", "sec", "filing",
    "10-k", "10-q", "balance", "cash", "cashflow", "free-cash-flow", "capex", "opex", "backlog",
    "subscriber", "subscribers", "shipment", "shipments", "deliveries", "inventory", "liquidity",
    "capital", "dividend", "yield", "ceo", "cfo", "board", "investors", "analysts", "wall",
}

NEGATION_MODIFIERS = {
    "not", "no", "never", "neither", "nor", "without", "hardly", "barely", "scarcely",
    "fail", "failed", "fails", "failing", "unable", "despite", "however", "although", "though",
    "but", "yet", "whereas", "while", "below", "under", "above", "over", "less", "more",
    "instead", "rather", "unlikely", "contrary", "offset", "offsetting",
}

# Multi-word financial phrases (higher salience!)
FINANCIAL_PHRASES: Dict[str, Tuple[str, float]] = {
    "beat expectations": ("bullish", 3.5),
    "beat estimates": ("bullish", 3.5),
    "raised guidance": ("bullish", 4.0),
    "raises guidance": ("bullish", 4.0),
    "record revenue": ("bullish", 3.5),
    "record profit": ("bullish", 3.5),
    "strong demand": ("bullish", 3.0),
    "margin expansion": ("bullish", 3.2),
    "share buyback": ("bullish", 2.8),
    "dividend hike": ("bullish", 2.8),
    "rate cut": ("catalyst", 2.8),
    "rate hike": ("catalyst", 2.8),
    "missed expectations": ("bearish", 3.5),
    "missed estimates": ("bearish", 3.5),
    "cut guidance": ("bearish", 4.0),
    "lowered guidance": ("bearish", 4.0),
    "profit warning": ("bearish", 4.2),
    "weak demand": ("bearish", 3.2),
    "margin pressure": ("bearish", 3.2),
    "supply chain": ("catalyst", 2.2),
    "operating profit": ("catalyst", 2.4),
    "net income": ("catalyst", 2.4),
    "free cash flow": ("catalyst", 2.5),
    "interest rates": ("catalyst", 2.5),
    "artificial intelligence": ("catalyst", 2.2),
    "data center": ("catalyst", 2.2),
    "cost cutting": ("catalyst", 2.3),
    "credit rating": ("catalyst", 2.5),
}

_METRIC_RE = re.compile(
    r"(?:[+\-]?\d+(?:[.,]\d+)?%|\$\d+(?:[.,]\d+)?\s?(?:[BMKTbmkt]|billion|million|trillion)?|"
    r"(?:EUR|USD|GBP|VND)\s?\d+(?:[.,]\d+)?\s?(?:[BMKTbmkt]|mn|bn)?|"
    r"\bQ[1-4]\b|\bFY\d{2,4}\b|\b(?:YoY|QoQ|MoM|bps)\b)",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-']{1,}")
_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were", "have", "has",
    "had", "will", "would", "could", "should", "been", "being", "its", "their", "they", "them",
    "into", "about", "after", "before", "during", "between", "through", "such", "also", "which",
    "when", "where", "who", "whom", "what", "than", "then", "there", "here", "some", "many",
    "most", "other", "each", "very", "just", "said", "says", "company", "according", "reported",
}


def _encode_no_warning(text: str, tokenizer: Any, add_special_tokens: bool = False) -> List[int]:
    """Encode arbitrary-length text without emitting >512 length warnings during budget counting."""
    prev_level = _HF_TOK_LOGGER.level
    _HF_TOK_LOGGER.setLevel(logging.ERROR)
    try:
        return tokenizer.encode(text, add_special_tokens=add_special_tokens, truncation=False)
    finally:
        _HF_TOK_LOGGER.setLevel(prev_level)


def count_model_tokens(text: str, tokenizer: Any) -> int:
    """Count exact WordPiece tokens (including [CLS] and [SEP]) using FinBERT's tokenizer."""
    if not text or not text.strip():
        return 0
    return len(_encode_no_warning(text, tokenizer, add_special_tokens=True))


def extract_financial_keywords(text: str, top_k: int = 30) -> Dict[str, Any]:
    """Detect and rank financial sentiment keywords, multi-word phrases, metrics, and negations."""
    if not text or not text.strip():
        return {
            "total_caught": 0,
            "bullish": [],
            "bearish": [],
            "catalyst": [],
            "metrics": [],
            "negations_detected": 0,
            "top_keywords": [],
        }

    lower = text.lower()
    bullish_counts: Counter = Counter()
    bearish_counts: Counter = Counter()
    catalyst_counts: Counter = Counter()
    metric_counts: Counter = Counter()
    negation_count = 0

    # 1. Catch multi-word financial phrases first
    for phrase, (cat, _weight) in FINANCIAL_PHRASES.items():
        hits = len(re.findall(r"\b" + re.escape(phrase) + r"\b", lower))
        if hits:
            if cat == "bullish":
                bullish_counts[phrase] += hits
            elif cat == "bearish":
                bearish_counts[phrase] += hits
            else:
                catalyst_counts[phrase] += hits

    # 2. Catch quantitative financial metrics (percentages, $, EUR, Q1-Q4, YoY, bps)
    for m in _METRIC_RE.findall(text):
        cleaned_m = re.sub(r"\s+", " ", m.strip())
        if cleaned_m:
            metric_counts[cleaned_m] += 1

    # 3. Catch single-word financial sentiment / catalyst / negation tokens
    for raw_word in _WORD_RE.findall(text):
        w = raw_word.lower().strip("'-")
        if not w or w in _STOPWORDS:
            continue
        if w in NEGATION_MODIFIERS:
            negation_count += 1
        if w in BULLISH_KEYWORDS:
            bullish_counts[w] += 1
        elif w in BEARISH_KEYWORDS:
            bearish_counts[w] += 1
        elif w in CATALYST_KEYWORDS:
            catalyst_counts[w] += 1

    ranked: List[Dict[str, Any]] = []
    for term, cnt in bullish_counts.items():
        w = FINANCIAL_PHRASES.get(term, ("bullish", 2.2))[1]
        ranked.append({"term": term, "count": cnt, "category": "bullish", "weight": round(w * cnt, 2)})
    for term, cnt in bearish_counts.items():
        w = FINANCIAL_PHRASES.get(term, ("bearish", 2.2))[1]
        ranked.append({"term": term, "count": cnt, "category": "bearish", "weight": round(w * cnt, 2)})
    for term, cnt in metric_counts.items():
        ranked.append({"term": term, "count": cnt, "category": "metric", "weight": round(2.0 * cnt, 2)})
    for term, cnt in catalyst_counts.items():
        w = FINANCIAL_PHRASES.get(term, ("catalyst", 1.5))[1]
        ranked.append({"term": term, "count": cnt, "category": "catalyst", "weight": round(w * cnt, 2)})

    ranked.sort(key=lambda x: (-x["weight"], -x["count"], x["term"]))

    total_caught = (
        sum(bullish_counts.values())
        + sum(bearish_counts.values())
        + sum(catalyst_counts.values())
        + sum(metric_counts.values())
    )

    return {
        "total_caught": total_caught,
        "bullish": [{"term": k, "count": v} for k, v in bullish_counts.most_common(15)],
        "bearish": [{"term": k, "count": v} for k, v in bearish_counts.most_common(15)],
        "catalyst": [{"term": k, "count": v} for k, v in catalyst_counts.most_common(12)],
        "metrics": [{"term": k, "count": v} for k, v in metric_counts.most_common(12)],
        "negations_detected": negation_count,
        "top_keywords": ranked[:top_k],
    }


def _score_sentence_salience(sentence: str, idx: int, total_sentences: int) -> Tuple[float, List[str]]:
    """Score a sentence by financial keyword density, metrics, negations, and position."""
    lower = sentence.lower()
    words = _WORD_RE.findall(sentence)
    word_count = max(1, len(words))

    score = 0.0
    matched: List[str] = []

    for phrase, (cat, w) in FINANCIAL_PHRASES.items():
        if phrase in lower:
            score += w
            matched.append(phrase)

    metrics = _METRIC_RE.findall(sentence)
    if metrics:
        score += min(4.0, len(metrics) * 1.4)
        matched.extend(m.strip() for m in metrics[:4])

    for raw in words:
        w = raw.lower().strip("'-")
        if w in BULLISH_KEYWORDS or w in BEARISH_KEYWORDS:
            score += 2.2
            matched.append(w)
        elif w in CATALYST_KEYWORDS:
            score += 1.0
            matched.append(w)
        elif w in NEGATION_MODIFIERS:
            score += 0.9

    # Normalize gently so ultra-long rambling sentences don't unfairly dominate crisp signal sentences
    density_score = score / (word_count ** 0.35)

    # Lead & conclusion sentences in financial reports/news carry high thesis weight
    if idx == 0:
        density_score += 1.8
    elif idx == total_sentences - 1 and total_sentences > 2:
        density_score += 1.1
    elif idx == 1:
        density_score += 0.6

    # Deduplicate matched preview list preserving order
    seen = set()
    uniq_matched = []
    for m in matched:
        if m not in seen:
            seen.add(m)
            uniq_matched.append(m)

    return round(density_score, 4), uniq_matched


def _extract_keyword_windows(text: str, tokenizer: Any, max_content_tokens: int, window_radius: int = 3) -> str:
    """Fallback/keyword-only mode: keep caught financial keywords + immediate context/negations <= budget."""
    raw_tokens = re.findall(r"\S+", text)
    if not raw_tokens:
        return ""

    # Identify indices of high-signal tokens (sentiment, metrics, catalysts, negations)
    anchor_indices = set()
    for i, tok in enumerate(raw_tokens):
        clean = tok.lower().strip(".,!?;:\"'()[]{}")
        if (
            clean in BULLISH_KEYWORDS
            or clean in BEARISH_KEYWORDS
            or clean in CATALYST_KEYWORDS
            or clean in NEGATION_MODIFIERS
            or _METRIC_RE.search(tok)
        ):
            anchor_indices.add(i)

    # Expand around anchors to preserve negation & short phrasing ("did not beat estimates")
    keep_indices = set()
    if anchor_indices:
        for i in anchor_indices:
            lo = max(0, i - window_radius)
            hi = min(len(raw_tokens) - 1, i + window_radius)
            for j in range(lo, hi + 1):
                keep_indices.add(j)
    else:
        # No domain keywords matched: keep head + tail words proportionally
        keep_indices = set(range(len(raw_tokens)))

    ordered_words = [raw_tokens[i] for i in sorted(keep_indices)]
    candidate = " ".join(ordered_words)

    # Trim strictly to exact WordPiece token budget using real FinBERT tokenizer
    ids = _encode_no_warning(candidate, tokenizer, add_special_tokens=False)
    if len(ids) <= max_content_tokens:
        return candidate

    # Keep 70% leading signal + 30% concluding signal so outlook/conclusion is never dropped
    head_n = int(max_content_tokens * 0.70)
    tail_n = max_content_tokens - head_n
    trimmed_ids = ids[:head_n] + ids[-tail_n:] if tail_n > 0 else ids[:max_content_tokens]
    return tokenizer.decode(trimmed_ids, skip_special_tokens=True).strip()


def compress_to_token_budget(
    text: str,
    tokenizer: Any,
    max_tokens: int = 512,
    strategy: str = "keyword_focus",
) -> Dict[str, Any]:
    """Compress arbitrary-length financial text into an exact <= `max_tokens` (max 512) budget.

    Strategies:
    - `keyword_focus` (default): Catches high-signal financial sentences (rich in bullish/bearish
      keywords, financial metrics, and negations), drops zero-signal corporate boilerplate/duplicates,
      and packs top signal sentences in original reading order up to exact <= max_tokens.
    - `keyword_only`: Extracts caught financial keywords & tight ±2-word modifier windows
      (negations + metrics) up to exact `max_tokens` cap.
    - `head_tail`: Keeps first 65% + last 35% of tokens if exceeding `max_tokens`.
    """
    budget = max(32, min(512, int(max_tokens)))
    max_content = budget - 2  # Reserve [CLS] and [SEP]

    cleaned = (text or "").strip()
    original_words = len(cleaned.split())
    original_tokens = count_model_tokens(cleaned, tokenizer)
    keywords_info = extract_financial_keywords(cleaned)

    if not cleaned:
        return {
            "distilled_text": "",
            "selected_sentences": [],
            "dropped_sentences": 0,
            "keywords": keywords_info,
            "token_budget": {
                "strategy": strategy,
                "max_tokens": budget,
                "original_words": 0,
                "original_tokens": 0,
                "compressed_words": 0,
                "compressed_tokens": 0,
                "was_compressed": False,
                "retention_pct": 100.0,
            },
        }

    # Mode: keyword_only explicitly distills to keyword + modifier stream
    if strategy == "keyword_only":
        distilled = _extract_keyword_windows(cleaned, tokenizer, max_content, window_radius=2)
        comp_tokens = count_model_tokens(distilled, tokenizer)
        return {
            "distilled_text": distilled,
            "selected_sentences": [distilled] if distilled else [],
            "dropped_sentences": 0,
            "keywords": keywords_info,
            "token_budget": {
                "strategy": "keyword_only",
                "max_tokens": budget,
                "original_words": original_words,
                "original_tokens": original_tokens,
                "compressed_words": len(distilled.split()),
                "compressed_tokens": comp_tokens,
                "was_compressed": comp_tokens < original_tokens,
                "retention_pct": round((comp_tokens / max(1, original_tokens)) * 100.0, 1),
            },
        }

    # If text already fits inside 512 tokens under keyword_focus / head_tail, keep 100% intact!
    if original_tokens <= budget:
        sentences = split_sentences(cleaned)
        return {
            "distilled_text": cleaned,
            "selected_sentences": sentences,
            "dropped_sentences": 0,
            "keywords": keywords_info,
            "token_budget": {
                "strategy": strategy,
                "max_tokens": budget,
                "original_words": original_words,
                "original_tokens": original_tokens,
                "compressed_words": original_words,
                "compressed_tokens": original_tokens,
                "was_compressed": False,
                "retention_pct": 100.0,
            },
        }

    # Text EXCEEDS 512 tokens -> smart compression!
    if strategy == "head_tail":
        ids = _encode_no_warning(cleaned, tokenizer, add_special_tokens=False)
        head_n = int(max_content * 0.65)
        tail_n = max_content - head_n
        distilled = tokenizer.decode(ids[:head_n] + ids[-tail_n:], skip_special_tokens=True).strip()
        comp_tokens = count_model_tokens(distilled, tokenizer)
        return {
            "distilled_text": distilled,
            "selected_sentences": split_sentences(distilled),
            "dropped_sentences": 0,
            "keywords": keywords_info,
            "token_budget": {
                "strategy": "head_tail",
                "max_tokens": budget,
                "original_words": original_words,
                "original_tokens": original_tokens,
                "compressed_words": len(distilled.split()),
                "compressed_tokens": comp_tokens,
                "was_compressed": True,
                "retention_pct": round((comp_tokens / max(1, original_tokens)) * 100.0, 1),
            },
        }

    # Default & optimal: `keyword_focus` — rank sentences by financial keyword salience,
    # filter out zero-keyword boilerplate & duplicate disclaimers, pack up to <= max_content tokens.
    sentences = split_sentences(cleaned)
    scored_sents = []
    seen_norm = set()
    for idx, sent in enumerate(sentences):
        norm = re.sub(r"\s+", " ", sent.lower()).strip()
        if norm in seen_norm:
            continue
        seen_norm.add(norm)

        salience, matched = _score_sentence_salience(sent, idx, len(sentences))
        tok_len = len(_encode_no_warning(sent, tokenizer, add_special_tokens=False))
        scored_sents.append(
            {
                "idx": idx,
                "sentence": sent,
                "salience": salience,
                "matched_keywords": matched,
                "has_signal": len(matched) > 0,
                "tokens": tok_len,
            }
        )

    # Prefer ONLY sentences that actually caught financial keywords / metrics so neutral boilerplate
    # never dilutes sentiment; fall back to all unique sentences only if zero keywords matched.
    signal_sents = [s for s in scored_sents if s["has_signal"]]
    candidate_pool = signal_sents if signal_sents else scored_sents
    ranked_sents = sorted(candidate_pool, key=lambda x: (-x["salience"], x["idx"]))

    chosen = []
    used_tokens = 0
    for item in ranked_sents:
        if item["tokens"] == 0:
            continue
        needed = item["tokens"] + (1 if chosen else 0)
        if used_tokens + needed <= max_content:
            chosen.append(item)
            used_tokens += needed

    # Fallback if a single giant unpunctuated block exceeded max_content
    if not chosen:
        distilled = _extract_keyword_windows(cleaned, tokenizer, max_content, window_radius=4)
        selected_list = [distilled] if distilled else []
        dropped = max(0, len(sentences) - len(selected_list))
    else:
        # Restore original reading order so narrative flow & contrast ("However...") remain coherent
        chosen.sort(key=lambda x: x["idx"])
        selected_list = [c["sentence"] for c in chosen]
        distilled = " ".join(selected_list)
        ids = _encode_no_warning(distilled, tokenizer, add_special_tokens=False)
        if len(ids) > max_content:
            distilled = tokenizer.decode(ids[:max_content], skip_special_tokens=True).strip()
        dropped = len(sentences) - len(chosen)

    comp_tokens = count_model_tokens(distilled, tokenizer)
    return {
        "distilled_text": distilled,
        "selected_sentences": selected_list,
        "dropped_sentences": dropped,
        "keywords": keywords_info,
        "token_budget": {
            "strategy": "keyword_focus",
            "max_tokens": budget,
            "original_words": original_words,
            "original_tokens": original_tokens,
            "compressed_words": len(distilled.split()),
            "compressed_tokens": comp_tokens,
            "was_compressed": True,
            "retention_pct": round((comp_tokens / max(1, original_tokens)) * 100.0, 1),
        },
    }


def extract_latest_news_keywords(
    articles: Sequence[Dict[str, Any]],
    tokenizer: Any,
    max_tokens: int = 512,
    top_k: int = 24,
) -> Dict[str, Any]:
    """Catch & rank financial keywords across the latest live news articles (newest weighted higher)
    and build a <=512 WordPiece token latest-news digest for holistic FinBERT scoring.
    """
    if not articles:
        return {
            "total_caught": 0,
            "bullish": [],
            "bearish": [],
            "catalyst": [],
            "metrics": [],
            "negations_detected": 0,
            "top_keywords": [],
            "latest_article_title": None,
            "latest_article_age_hours": None,
            "digest_text": "",
            "token_budget": {
                "strategy": "latest_news_keywords",
                "max_tokens": max_tokens,
                "original_words": 0,
                "original_tokens": 0,
                "compressed_words": 0,
                "compressed_tokens": 0,
                "was_compressed": False,
                "retention_pct": 100.0,
            },
            "per_article_keywords": [],
        }

    # Sort freshest articles first so breaking news keywords carry maximum recency weight
    ordered = sorted(
        list(articles),
        key=lambda a: a.get("age_hours") if a.get("age_hours") is not None else 1e9,
    )

    weighted_terms: Dict[Tuple[str, str], Dict[str, Any]] = {}
    per_article_keywords: List[List[Dict[str, Any]]] = []
    negations_total = 0
    total_caught = 0
    combined_parts: List[str] = []

    for rank_idx, art in enumerate(ordered):
        text_piece = (art.get("analysis_text") or art.get("title") or "").strip()
        if not text_piece:
            per_article_keywords.append([])
            continue
        combined_parts.append(text_piece)

        recency_w = float(art.get("recency_weight", 1.0))
        # Extra freshness bonus for the top 3 newest breaking articles
        fresh_bonus = 1.45 if rank_idx == 0 else (1.20 if rank_idx <= 2 else 1.0)
        eff_weight = max(0.15, recency_w) * fresh_bonus

        kw = extract_financial_keywords(text_piece, top_k=12)
        negations_total += kw["negations_detected"]
        total_caught += kw["total_caught"]
        per_article_keywords.append(kw["top_keywords"][:6])

        for item in kw["top_keywords"]:
            key = (item["term"], item["category"])
            if key not in weighted_terms:
                weighted_terms[key] = {
                    "term": item["term"],
                    "category": item["category"],
                    "count": 0,
                    "article_hits": 0,
                    "recency_score": 0.0,
                    "in_latest": False,
                }
            entry = weighted_terms[key]
            entry["count"] += item["count"]
            entry["article_hits"] += 1
            entry["recency_score"] += item["weight"] * eff_weight
            if rank_idx <= 2:
                entry["in_latest"] = True

    ranked = sorted(
        weighted_terms.values(),
        key=lambda x: (-x["recency_score"], -x["article_hits"], -x["count"], x["term"]),
    )
    for r in ranked:
        r["recency_score"] = round(r["recency_score"], 2)

    combined_text = "\n".join(combined_parts)
    compressed = compress_to_token_budget(
        combined_text, tokenizer, max_tokens=max_tokens, strategy="keyword_focus"
    )
    tb = dict(compressed["token_budget"])
    tb["strategy"] = "latest_news_keywords"

    bullish = [r for r in ranked if r["category"] == "bullish"][:12]
    bearish = [r for r in ranked if r["category"] == "bearish"][:12]
    catalyst = [r for r in ranked if r["category"] == "catalyst"][:10]
    metrics = [r for r in ranked if r["category"] == "metric"][:10]

    # Map per-article keywords back to original article order using object id
    kw_by_id = {id(art): kws for art, kws in zip(ordered, per_article_keywords)}
    aligned_per_article = [kw_by_id.get(id(art), []) for art in articles]

    return {
        "total_caught": total_caught,
        "bullish": bullish,
        "bearish": bearish,
        "catalyst": catalyst,
        "metrics": metrics,
        "negations_detected": negations_total,
        "top_keywords": ranked[:top_k],
        "latest_article_title": ordered[0].get("title"),
        "latest_article_age_hours": ordered[0].get("age_hours"),
        "digest_text": compressed["distilled_text"],
        "token_budget": tb,
        "per_article_keywords": aligned_per_article,
    }
