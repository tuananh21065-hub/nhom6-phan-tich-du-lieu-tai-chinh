"""CLI Verification & Live Cross-Check tool for FinBERT.

Usage:
    python scripts/verify.py
    python scripts/verify.py --symbol AAPL
    python scripts/verify.py --symbol NVDA --av_key YOUR_ALPHA_VANTAGE_KEY
"""

import argparse
import json
import os
import sys
import warnings

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore", message=".*pynvml.*")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from dotenv import load_dotenv

load_dotenv()

from finbert.engine import FinBERTService
from finbert.news import NewsAggregator
from finbert.verification import run_ground_truth_benchmark, run_live_market_crosscheck


def main():
    parser = argparse.ArgumentParser(
        description="Verify FinBERT accuracy against ground-truth benchmarks & live external market sources."
    )
    parser.add_argument("--symbol", type=str, default="NVDA", help="Ticker to cross-check (default: NVDA)")
    parser.add_argument("--av_key", type=str, default="", help="Optional Alpha Vantage free API key")
    parser.add_argument("--skip_live", action="store_true", help="Run only offline ground-truth benchmark")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference")
    parser.add_argument("--json_out", type=str, default="", help="Optional path to save full JSON report")
    args = parser.parse_args()

    svc = FinBERTService(device_preference="cpu" if args.cpu else "auto")
    bench = run_ground_truth_benchmark(svc, REPO_ROOT)

    m = bench["metrics"]
    cc = bench["canonical_check"]
    kw = bench["keyword_512_selftest"]
    ig = bench["integrity"]

    print("\n" + "=" * 72)
    print("  FINBERT VERIFICATION & GROUND-TRUTH BENCHMARK REPORT")
    print("=" * 72)
    print(f"  Overall Verdict     : {bench['verdict']}")
    print(f"  Hardware            : {bench['device']['device_name']} (fp16={bench['device']['fp16']})")
    print(f"  HF SHA-256 Match    : {'VERIFIED' if ig['verified'] else 'UNVERIFIED'} ({ig.get('file')})")
    print(
        f"  ProsusAI examples   : {m['examples_csv_matches']}/{m['examples_csv_total']} "
        f"({m['examples_csv_accuracy_pct']}%)"
    )
    print(
        f"  Total Ground Truth  : {m['exact_matches']}/{m['total_cases']} "
        f"({m['accuracy_pct']}%) | Macro-F1 = {m['macro_f1']}"
    )
    print(
        f"  Canonical Drift     : actual={cc['actual_score']:+.6f} vs HF ref={cc['reference_score']:+.6f} "
        f"(|diff|={cc['abs_drift']:.6f}) -> {'OK' if cc['passed'] else 'FAIL'}"
    )
    print(
        f"  512-Token Keyword   : {kw['original_words']}w ({kw['original_tokens']}t) -> "
        f"{kw['compressed_tokens']}/{kw['max_tokens']}t | pred={kw['prediction']} ({kw['sentiment_score']:+.4f}) "
        f"-> {'OK' if kw['passed'] else 'FAIL'}"
    )

    report = {"benchmark": bench}

    if not args.skip_live:
        news = NewsAggregator()
        xc = run_live_market_crosscheck(svc, news, symbol=args.symbol, alpha_vantage_key=args.av_key)
        report["crosscheck"] = xc

        fb_sym = xc["finbert_ticker"]
        pr = xc["price_crosscheck"]["market_data"]
        pr_al = xc["price_crosscheck"]["alignment"]
        fng = xc["crypto_fng_crosscheck"]["alternative_me"]
        fb_btc = xc["crypto_fng_crosscheck"]["finbert_btc"]
        c_al = xc["crypto_fng_crosscheck"]["alignment"]
        av = xc["alpha_vantage_crosscheck"]["external_ai"]

        print("-" * 72)
        print(f"  LIVE EXTERNAL CROSS-CHECK ({xc['symbol']})")
        print("-" * 72)
        print(
            f"  FinBERT {xc['symbol']:<8}    : Gauge {fb_sym['gauge']}/100 ({fb_sym['zone']}) | "
            f"Score={fb_sym['weighted_score']:+.4f} ({fb_sym['article_count']} news)"
        )
        if pr.get("status") == "ok":
            print(
                f"  Yahoo Price {pr['symbol']:<6}  : {pr['price']} {pr['currency']} | "
                f"1D={pr['change_1d_pct']:+.2f}% | 5D={pr['change_5d_pct']:+.2f}% ({pr['price_trend']})"
            )
            if pr_al:
                print(f"  -> Price Alignment  : {pr_al['label_vi']}")
        if fng.get("status") == "ok":
            print(
                f"  Alternative.me F&G  : {fng['value']}/100 ({fng['classification']}) vs "
                f"FinBERT BTC {fb_btc['gauge']}/100"
            )
            if c_al:
                print(f"  -> Crypto Alignment : {c_al['label_vi']} (delta={c_al['delta_points']} pts)")
        if av.get("status") == "ok":
            print(
                f"  Alpha Vantage AI    : Gauge {av['gauge']}/100 ({av['label']}, raw={av['raw_score']:+.4f})"
            )
        else:
            print(f"  Alpha Vantage AI    : {av.get('status')} ({av.get('note') or av.get('error', '')})")

    print("=" * 72)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"Saved JSON report to: {os.path.abspath(args.json_out)}")


if __name__ == "__main__":
    main()
