"""CLI tool to run GPU-accelerated FinBERT sentiment analysis on .txt, .csv, or .pdf files.

Supports automatic financial keyword catching & <=512 WordPiece token compression for long documents.
"""

import argparse
import json
import os
import sys
import warnings

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore", message=".*pynvml.*")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pandas as pd

from finbert.engine import FinBERTService, extract_text_from_file


def main():
    parser = argparse.ArgumentParser(
        description="FinBERT Financial Sentiment Analyzer (GPU-accelerated, <=512 Token Keyword Catcher, TXT/CSV/PDF)"
    )
    parser.add_argument("-a", action="store_true", default=False, help="Legacy compatibility flag")
    parser.add_argument(
        "--text_path", type=str, required=True, help="Path to input file (.txt, .csv, or .pdf)"
    )
    parser.add_argument(
        "--output_dir", type=str, default="output", help="Directory where predictions will be saved"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="ProsusAI/finbert",
        help="Hugging Face model id or local fine-tuned model directory",
    )
    parser.add_argument(
        "--mode",
        choices=["keyword_focus", "keyword_only", "head_tail", "full_sentences"],
        default="keyword_focus",
        help="Compression & scoring mode for long documents (default: keyword_focus)",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=512,
        help="Maximum WordPiece token budget for distilled inference (32-512, default: 512)",
    )
    parser.add_argument(
        "--batch_size", type=int, default=32, help="Inference batch size (default: 32)"
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=256,
        help="Max token length per individual sentence (default: 256, max: 512)",
    )
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference even if CUDA GPU is available")
    parser.add_argument(
        "--format",
        choices=["csv", "json"],
        default="csv",
        help="Output format: csv (default) or json",
    )

    args = parser.parse_args()

    if not os.path.isfile(args.text_path):
        print(f"Error: input file not found: {args.text_path}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.text_path, "rb") as f:
        raw_bytes = f.read()
    text = extract_text_from_file(args.text_path, raw_bytes)

    svc = FinBERTService(
        model_path=args.model_path,
        device_preference="cpu" if args.cpu else "auto",
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
    print(f"[FinBERT] Ready on {svc.device_name} (fp16={svc.use_fp16}, mode={args.mode})")

    analysis = svc.analyze_text(
        text,
        max_length=args.max_length,
        mode=args.mode,
        max_tokens=args.max_tokens,
    )

    out_name = "predictions.json" if args.format == "json" else "predictions.csv"
    out_path = os.path.join(args.output_dir, out_name)

    if args.format == "json":
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(analysis, f, ensure_ascii=False, indent=2)
    else:
        rows = [
            {
                "sentence": s["sentence"],
                "logit": s["logit"],
                "prediction": s["prediction"],
                "sentiment_score": s["sentiment_score"],
                "selected_for_512": s.get("selected_for_512", True),
            }
            for s in analysis["sentences"]
        ]
        pd.DataFrame(rows).to_csv(out_path, sep=",", index=False, encoding="utf-8")

    s = analysis["summary"]
    tb = analysis["token_budget"]
    kw = analysis["keywords"]
    top_terms = ", ".join(f"{k['term']}({k['count']})" for k in kw["top_keywords"][:10])

    print("\n" + "=" * 68)
    print(f"  Mode               : {analysis['mode']}")
    print(
        f"  Token Budget       : {tb['original_words']} words ({tb['original_tokens']} tokens) -> "
        f"{tb['compressed_tokens']}/{tb['max_tokens']} tokens "
        f"({'COMPRESSED' if tb['was_compressed'] else 'FITS IN FULL'})"
    )
    print(
        f"  Keywords Caught    : {kw['total_caught']} total | "
        f"Bullish={len(kw['bullish'])} | Bearish={len(kw['bearish'])} | Metrics={len(kw['metrics'])}"
    )
    if top_terms:
        print(f"  Top Keywords       : {top_terms}")
    print(
        f"  Sentences          : {s['sentence_count']} total "
        f"(Pos={s['counts']['positive']} | Neu={s['counts']['neutral']} | Neg={s['counts']['negative']})"
    )
    print(
        f"  512-Token Verdict  : {s['prediction'].upper()} | Score={s['sentiment_score']:+.4f} "
        f"(Sent Avg={s['sentence_avg_score']:+.4f})"
    )
    print(f"  Market Gauge       : {s['gauge']}/100 ({s['zone']} - {s['signal_bias']})")
    print(f"  Saved Output       : {os.path.abspath(out_path)}")
    print("=" * 68)


if __name__ == "__main__":
    main()
