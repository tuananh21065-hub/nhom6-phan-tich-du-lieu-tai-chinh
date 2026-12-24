"""Vietnamese stock market glossary, language detector & cached Vi->En financial translator.

Enables 100% coverage of Vietnamese stocks (HOSE / HNX / UPCOM) and Vietnamese financial reports
while keeping the exact official `ProsusAI/finbert` (SHA-256 verified) English weights intact.
"""

from __future__ import annotations

import logging
import re
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote_plus

import httpx

logger = logging.getLogger(__name__)

# Vietnamese-specific accented characters (distinguishes Vietnamese from ASCII English cleanly)
_VN_DIACRITIC_RE = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]"
)
_VN_CUE_WORDS = (
    "cổ phiếu", "chứng khoán", "lợi nhuận", "doanh thu", "thị trường", "khối ngoại",
    "tăng trần", "giảm sàn", "nằm sàn", "bán tháo", "mua ròng", "bán ròng", "vn-index",
    "ngân hàng", "cổ tức", "trái phiếu", "nợ xấu", "tỷ đồng", "nghìn tỷ",
)

# Comprehensive Vietnam stock directory (VN30 + major HOSE/HNX tickers)
VIETNAM_STOCKS: Dict[str, Dict[str, Any]] = {
    "VNINDEX": {"name": "VN-Index", "aliases": ["vn-index", "vnindex", "chứng khoán việt nam", "sàn hose"], "sector": "Index", "yahoo": "VNM"},
    "VN-INDEX": {"name": "VN-Index", "aliases": ["vn-index", "vnindex", "chứng khoán việt nam", "sàn hose"], "sector": "Index", "yahoo": "VNM"},
    "VN30": {"name": "VN30", "aliases": ["vn30", "rổ vn30", "nhóm trụ"], "sector": "Index", "yahoo": "VNM"},
    "FPT": {"name": "Tập đoàn FPT", "aliases": ["fpt", "tập đoàn fpt"], "sector": "Công nghệ", "yahoo": "FPT.VN"},
    "CMG": {"name": "Tập đoàn Công nghệ CMC", "aliases": ["cmg", "cmc"], "sector": "Công nghệ", "yahoo": "CMG.VN"},
    "CTR": {"name": "Viettel Construction", "aliases": ["ctr", "viettel construction"], "sector": "Viễn thông", "yahoo": "CTR.VN"},
    "VNM": {"name": "Vinamilk", "aliases": ["vnm", "vinamilk", "sữa việt nam"], "sector": "Tiêu dùng", "yahoo": "VNM.VN"},
    "MSN": {"name": "Tập đoàn Masan", "aliases": ["msn", "masan"], "sector": "Tiêu dùng", "yahoo": "MSN.VN"},
    "MWG": {"name": "Thế Giới Di Động", "aliases": ["mwg", "thế giới di động", "bách hóa xanh"], "sector": "Bán lẻ", "yahoo": "MWG.VN"},
    "PNJ": {"name": "Vàng bạc Đá quý Phú Nhuận", "aliases": ["pnj", "phú nhuận"], "sector": "Bán lẻ", "yahoo": "PNJ.VN"},
    "SAB": {"name": "Sabeco", "aliases": ["sab", "sabeco"], "sector": "Tiêu dùng", "yahoo": "SAB.VN"},
    "VCB": {"name": "Vietcombank", "aliases": ["vcb", "vietcombank"], "sector": "Ngân hàng", "yahoo": "VCB.VN"},
    "BID": {"name": "BIDV", "aliases": ["bid", "bidv"], "sector": "Ngân hàng", "yahoo": "BID.VN"},
    "CTG": {"name": "VietinBank", "aliases": ["ctg", "vietinbank"], "sector": "Ngân hàng", "yahoo": "CTG.VN"},
    "TCB": {"name": "Techcombank", "aliases": ["tcb", "techcombank"], "sector": "Ngân hàng", "yahoo": "TCB.VN"},
    "MBB": {"name": "MBBank", "aliases": ["mbb", "mbbank", "ngân hàng quân đội"], "sector": "Ngân hàng", "yahoo": "MBB.VN"},
    "VPB": {"name": "VPBank", "aliases": ["vpb", "vpbank"], "sector": "Ngân hàng", "yahoo": "VPB.VN"},
    "ACB": {"name": "Ngân hàng Á Châu", "aliases": ["acb", "ngân hàng á châu"], "sector": "Ngân hàng", "yahoo": "ACB.VN"},
    "STB": {"name": "Sacombank", "aliases": ["stb", "sacombank"], "sector": "Ngân hàng", "yahoo": "STB.VN"},
    "HDB": {"name": "HDBank", "aliases": ["hdb", "hdbank"], "sector": "Ngân hàng", "yahoo": "HDB.VN"},
    "TPB": {"name": "TPBank", "aliases": ["tpb", "tpbank"], "sector": "Ngân hàng", "yahoo": "TPB.VN"},
    "SHB": {"name": "SHB", "aliases": ["shb"], "sector": "Ngân hàng", "yahoo": "SHB.VN"},
    "LPB": {"name": "LPBank", "aliases": ["lpb", "lpbank"], "sector": "Ngân hàng", "yahoo": "LPB.VN"},
    "MSB": {"name": "MSB", "aliases": ["msb", "hàng hải"], "sector": "Ngân hàng", "yahoo": "MSB.VN"},
    "VIB": {"name": "VIB", "aliases": ["vib"], "sector": "Ngân hàng", "yahoo": "VIB.VN"},
    "HPG": {"name": "Tập đoàn Hòa Phát", "aliases": ["hpg", "hòa phát", "hoa phat"], "sector": "Thép", "yahoo": "HPG.VN"},
    "HSG": {"name": "Tập đoàn Hoa Sen", "aliases": ["hsg", "hoa sen"], "sector": "Thép", "yahoo": "HSG.VN"},
    "NKG": {"name": "Thép Nam Kim", "aliases": ["nkg", "nam kim"], "sector": "Thép", "yahoo": "NKG.VN"},
    "VIC": {"name": "Vingroup", "aliases": ["vic", "vingroup", "vinfast"], "sector": "Bất động sản", "yahoo": "VIC.VN"},
    "VHM": {"name": "Vinhomes", "aliases": ["vhm", "vinhomes"], "sector": "Bất động sản", "yahoo": "VHM.VN"},
    "VRE": {"name": "Vincom Retail", "aliases": ["vre", "vincom retail"], "sector": "Bất động sản", "yahoo": "VRE.VN"},
    "NVL": {"name": "Novaland", "aliases": ["nvl", "novaland"], "sector": "Bất động sản", "yahoo": "NVL.VN"},
    "DXG": {"name": "Đất Xanh", "aliases": ["dxg", "đất xanh"], "sector": "Bất động sản", "yahoo": "DXG.VN"},
    "DIG": {"name": "DIC Corp", "aliases": ["dig", "dic corp"], "sector": "Bất động sản", "yahoo": "DIG.VN"},
    "PDR": {"name": "Phát Đạt", "aliases": ["pdr", "phát đạt"], "sector": "Bất động sản", "yahoo": "PDR.VN"},
    "KBC": {"name": "Kinh Bắc", "aliases": ["kbc", "kinh bắc"], "sector": "BĐS Khu công nghiệp", "yahoo": "KBC.VN"},
    "KDH": {"name": "Khang Điền", "aliases": ["kdh", "khang điền"], "sector": "Bất động sản", "yahoo": "KDH.VN"},
    "NLG": {"name": "Nam Long", "aliases": ["nlg", "nam long"], "sector": "Bất động sản", "yahoo": "NLG.VN"},
    "SSI": {"name": "Chứng khoán SSI", "aliases": ["ssi"], "sector": "Chứng khoán", "yahoo": "SSI.VN"},
    "VND": {"name": "Chứng khoán VNDirect", "aliases": ["vnd", "vndirect"], "sector": "Chứng khoán", "yahoo": "VND.VN"},
    "VCI": {"name": "Chứng khoán Vietcap", "aliases": ["vci", "vietcap"], "sector": "Chứng khoán", "yahoo": "VCI.VN"},
    "HCM": {"name": "Chứng khoán HSC", "aliases": ["hcm", "hsc"], "sector": "Chứng khoán", "yahoo": "HCM.VN"},
    "FTS": {"name": "Chứng khoán FPTS", "aliases": ["fts", "fpts"], "sector": "Chứng khoán", "yahoo": "FTS.VN"},
    "GAS": {"name": "PV Gas", "aliases": ["gas", "pv gas"], "sector": "Dầu khí", "yahoo": "GAS.VN"},
    "PVD": {"name": "PV Drilling", "aliases": ["pvd", "pv drilling"], "sector": "Dầu khí", "yahoo": "PVD.VN"},
    "PVS": {"name": "PTSC", "aliases": ["pvs", "ptsc"], "sector": "Dầu khí", "yahoo": "PVS.VN"},
    "PLX": {"name": "Petrolimex", "aliases": ["plx", "petrolimex"], "sector": "Dầu khí", "yahoo": "PLX.VN"},
    "BSR": {"name": "Lọc hóa dầu Bình Sơn", "aliases": ["bsr", "bình sơn"], "sector": "Dầu khí", "yahoo": "BSR.VN"},
    "DGC": {"name": "Hóa chất Đức Giang", "aliases": ["dgc", "đức giang"], "sector": "Hóa chất", "yahoo": "DGC.VN"},
    "GVR": {"name": "Tập đoàn Cao su Việt Nam", "aliases": ["gvr", "cao su việt nam"], "sector": "Công nghiệp", "yahoo": "GVR.VN"},
    "REE": {"name": "Cơ điện lạnh REE", "aliases": ["ree"], "sector": "Điện & Hạ tầng", "yahoo": "REE.VN"},
    "VJC": {"name": "Vietjet Air", "aliases": ["vjc", "vietjet"], "sector": "Hàng không", "yahoo": "VJC.VN"},
    "HVN": {"name": "Vietnam Airlines", "aliases": ["hvn", "vietnam airlines"], "sector": "Hàng không", "yahoo": "HVN.VN"},
    "VHC": {"name": "Thủy sản Vĩnh Hoàn", "aliases": ["vhc", "vĩnh hoàn"], "sector": "Thủy sản", "yahoo": "VHC.VN"},
}

# Vietnam stock-market idioms -> clear financial English phrases (applied BEFORE machine translation
# so ambiguous idioms like "tăng trần", "nằm sàn", "khối ngoại bán ròng" keep exact financial polarity)
VN_FINANCIAL_GLOSSARY: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\b(?:tăng\s+kịch\s+trần|tăng\s+trần|kịch\s+trần|tím\s+lịm)\b", re.IGNORECASE), "surged strongly to the daily upper price limit"),
    (re.compile(r"\b(?:giảm\s+kịch\s+sàn|giảm\s+sàn|nằm\s+sàn|lau\s+sàn|chạm\s+sàn)\b", re.IGNORECASE), "plunged sharply to the daily lower price limit"),
    (re.compile(r"\b(?:bán\s+tháo|xả\s+hàng\s+mạnh|áp\s+lực\s+bán\s+tháo)\b", re.IGNORECASE), "heavy sell-off"),
    (re.compile(r"\b(?:khối\s+ngoại\s+mua\s+ròng|nhà\s+đầu\s+tư\s+nước\s+ngoài\s+mua\s+ròng)\b", re.IGNORECASE), "foreign investors net buying strongly"),
    (re.compile(r"\b(?:khối\s+ngoại\s+bán\s+ròng|nhà\s+đầu\s+tư\s+nước\s+ngoài\s+bán\s+ròng)\b", re.IGNORECASE), "foreign investors heavy net selling"),
    (re.compile(r"\b(?:tự\s+doanh\s+mua\s+ròng)\b", re.IGNORECASE), "proprietary trading desks net buying"),
    (re.compile(r"\b(?:tự\s+doanh\s+bán\s+ròng)\b", re.IGNORECASE), "proprietary trading desks net selling"),
    (re.compile(r"\b(?:mua\s+ròng)\b", re.IGNORECASE), "net buying"),
    (re.compile(r"\b(?:bán\s+ròng)\b", re.IGNORECASE), "net selling"),
    (re.compile(r"\b(?:bắt\s+đáy|lực\s+cầu\s+bắt\s+đáy)\b", re.IGNORECASE), "bargain-hunting buying demand"),
    (re.compile(r"\b(?:vượt\s+đỉnh\s+lịch\s+sử|lập\s+đỉnh\s+lịch\s+sử|phá\s+đỉnh)\b", re.IGNORECASE), "surged to an all-time record high"),
    (re.compile(r"\b(?:về\s+đáy|thủng\s+đáy|rơi\s+về\s+đáy|chạm\s+đáy)\b", re.IGNORECASE), "fell sharply to multi-year lows"),
    (re.compile(r"\b(?:báo\s+lãi\s+kỷ\s+lục|lợi\s+nhuận\s+kỷ\s+lục|lãi\s+đột\s+biến)\b", re.IGNORECASE), "reported record surging profit"),
    (re.compile(r"\b(?:báo\s+lỗ|thua\s+lỗ\s+nặng|lỗ\s+ròng|lỗ\s+lũy\s+kế)\b", re.IGNORECASE), "reported heavy net losses"),
    (re.compile(r"\b(?:nợ\s+xấu\s+tăng\s+mạnh|nợ\s+xấu\s+gia\s+tăng|tỷ\s+lệ\s+nợ\s+xấu\s+tăng)\b", re.IGNORECASE), "rising non-performing loans and credit risk"),
    (re.compile(r"\b(?:nợ\s+xấu\s+giảm|kiểm\s+soát\s+tốt\s+nợ\s+xấu)\b", re.IGNORECASE), "declining non-performing loans and improved asset quality"),
    (re.compile(r"\b(?:vỡ\s+nợ\s+trái\s+phiếu|chậm\s+trả\s+trái\s+phiếu)\b", re.IGNORECASE), "bond payment default and liquidity distress"),
    (re.compile(r"\b(?:call\s+margin|giải\s+chấp\s+cổ\s+phiếu|cắt\s+margin)\b", re.IGNORECASE), "forced margin call liquidation"),
    (re.compile(r"\b(?:nâng\s+hạng\s+thị\s+trường)\b", re.IGNORECASE), "emerging stock market upgrade"),
    (re.compile(r"\b(?:chia\s+cổ\s+tức\s+tiền\s+mặt|trả\s+cổ\s+tức\s+cao)\b", re.IGNORECASE), "generous cash dividend payout"),
    (re.compile(r"\b(?:phát\s+hành\s+thêm|pha\s+loãng\s+cổ\s+phiếu)\b", re.IGNORECASE), "new share issuance and equity dilution"),
    (re.compile(r"\b(?:bị\s+cảnh\s+báo|đưa\s+vào\s+diện\s+kiểm\s+soát|đình\s+chỉ\s+giao\s+dịch|hủy\s+niêm\s+yết)\b", re.IGNORECASE), "regulatory trading warning and suspension risk"),
    (re.compile(r"\b(?:đăng\s+ký\s+bán\s+cổ\s+phiếu|bán\s+ra\s+cổ\s+phiếu)\b", re.IGNORECASE), "insiders registered to sell shares"),
    (re.compile(r"\b(?:đăng\s+ký\s+mua\s+cổ\s+phiếu|mua\s+vào\s+cổ\s+phiếu)\b", re.IGNORECASE), "insiders registered to buy shares"),
    (re.compile(r"\b(?:tăng\s+trưởng\s+hai\s+chữ\s+số|tăng\s+trưởng\s+mạnh)\b", re.IGNORECASE), "strong double-digit earnings growth"),
    (re.compile(r"\b(?:sụt\s+giảm\s+mạnh|lao\s+dốc|bốc\s+hơi)\b", re.IGNORECASE), "plunged sharply"),
    (re.compile(r"\b(?:hồi\s+phục\s+mạnh|bứt\s+phá|bật\s+tăng)\b", re.IGNORECASE), "rebounded strongly"),
    (re.compile(r"\b(?:đi\s+ngang|lình\s+xình|giằng\s+co)\b", re.IGNORECASE), "traded sideways in a flat neutral range"),
    (re.compile(r"\b(?:lãi\s+suất\s+giảm|hạ\s+lãi\s+suất)\b", re.IGNORECASE), "interest rate cut supporting market liquidity"),
    (re.compile(r"\b(?:lãi\s+suất\s+tăng|tăng\s+lãi\s+suất)\b", re.IGNORECASE), "interest rate hike tightening liquidity"),
    (re.compile(r"\b(?:tỷ\s+giá\s+nóng|áp\s+lực\s+tỷ\s+giá)\b", re.IGNORECASE), "exchange rate depreciation pressure"),
]


def is_vietnamese(text: str) -> bool:
    """Detect whether `text` contains Vietnamese prose/financial content."""
    if not text or not isinstance(text, str):
        return False
    # Fast check: Vietnamese diacritics count
    diacritics = _VN_DIACRITIC_RE.findall(text)
    if len(diacritics) >= 3:
        return True
    low = text.lower()
    if any(cue in low for cue in _VN_CUE_WORDS):
        return True
    return len(diacritics) >= 1 and len(text.split()) <= 12


def is_vietnam_ticker(query: str) -> bool:
    """Return True if `query` matches a known Vietnamese stock ticker or Vietnamese text."""
    q = (query or "").strip()
    if not q:
        return False
    upper = q.upper()
    if upper in VIETNAM_STOCKS or upper.endswith(".VN"):
        return True
    if is_vietnamese(q):
        return True
    return False


def get_vietnam_stock_info(query: str) -> Dict[str, Any]:
    """Return normalized metadata (name, aliases, yahoo symbol) for a Vietnam stock query."""
    raw = (query or "VNINDEX").strip()
    upper = raw.upper().replace(".VN", "")
    if upper in VIETNAM_STOCKS:
        return {"symbol": upper, **VIETNAM_STOCKS[upper]}

    # Support arbitrary 3-letter HOSE/HNX/UPCOM stock codes (e.g. DGW, DPM, BMP, IMP...)
    if re.match(r"^[A-Z0-9]{3}$", upper):
        return {
            "symbol": upper,
            "name": f"Cổ phiếu {upper}",
            "aliases": [upper.lower()],
            "sector": "Chứng khoán VN",
            "yahoo": f"{upper}.VN",
        }

    return {
        "symbol": raw,
        "name": raw,
        "aliases": [raw.lower()],
        "sector": "Thị trường VN",
        "yahoo": "",
    }


def apply_vn_financial_glossary(text: str) -> Tuple[str, List[str]]:
    """Pre-normalize Vietnamese stock idioms before translation; returns (normalized_text, matched_terms)."""
    matched: List[str] = []
    out = text
    for pattern, replacement in VN_FINANCIAL_GLOSSARY:
        found = pattern.findall(out)
        if found:
            matched.extend(f.strip() for f in found if f and f.strip())
            out = pattern.sub(replacement, out)
    # Deduplicate matched terms preserving order
    seen = set()
    uniq = []
    for m in matched:
        ml = m.lower()
        if ml not in seen:
            seen.add(ml)
            uniq.append(m)
    return out, uniq


class VietnameseTranslator:
    """Thread-safe, LRU-cached Vietnamese -> English financial translator (free, zero API key)."""

    def __init__(self, cache_size: int = 4096, timeout: float = 8.0):
        self._cache: OrderedDict[str, Tuple[str, List[str]]] = OrderedDict()
        self._cache_size = cache_size
        self._timeout = timeout
        self._lock = threading.Lock()
        self._headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/128.0.0.0 Safari/537.36"
        }

    def _cache_get(self, key: str) -> Optional[Tuple[str, List[str]]]:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        return None

    def _cache_set(self, key: str, value: Tuple[str, List[str]]):
        with self._lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)

    def _translate_chunk(self, chunk: str) -> str:
        """Translate a single <=1200-char chunk from Vietnamese to English via GTX with MyMemory fallback."""
        q = quote_plus(chunk)
        # 1. Primary: Google Translate GTX endpoint (free, fast, reliable)
        try:
            url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl=vi&tl=en&dt=t&q={q}"
            with httpx.Client(timeout=self._timeout, follow_redirects=True, headers=self._headers) as client:
                r = client.get(url)
                if r.status_code == 200:
                    data = r.json()
                    if isinstance(data, list) and data and isinstance(data[0], list):
                        text_out = "".join(seg[0] for seg in data[0] if isinstance(seg, list) and seg[0])
                        if text_out.strip():
                            return text_out.strip()
        except Exception as exc:
            logger.debug("GTX translate fallback triggered: %s", exc)

        # 2. Backup: MyMemory free translation API (500-char limit per chunk)
        try:
            sub_chunks = [chunk[i : i + 450] for i in range(0, len(chunk), 450)]
            out_parts = []
            with httpx.Client(timeout=self._timeout, follow_redirects=True, headers=self._headers) as client:
                for sc in sub_chunks:
                    rm = client.get(
                        f"https://api.mymemory.translated.net/get?q={quote_plus(sc)}&langpair=vi|en"
                    )
                    if rm.status_code == 200:
                        t = rm.json().get("responseData", {}).get("translatedText", "")
                        if t:
                            out_parts.append(t)
            if out_parts:
                return " ".join(out_parts).strip()
        except Exception as exc:
            logger.warning("MyMemory translate failed: %s", exc)

        return chunk

    def translate_vi_to_en(self, text: str) -> Dict[str, Any]:
        """Translate Vietnamese financial text to English with stock glossary normalization."""
        cleaned = (text or "").strip()
        if not cleaned:
            return {"original": "", "translated": "", "was_translated": False, "vn_idioms_matched": []}

        if not is_vietnamese(cleaned):
            return {
                "original": cleaned,
                "translated": cleaned,
                "was_translated": False,
                "vn_idioms_matched": [],
            }

        cached = self._cache_get(cleaned)
        if cached is not None:
            return {
                "original": cleaned,
                "translated": cached[0],
                "was_translated": True,
                "vn_idioms_matched": cached[1],
            }

        normalized, idioms = apply_vn_financial_glossary(cleaned)

        # Split long documents into <=1100-char chunks along line/sentence boundaries
        chunks: List[str] = []
        buf = ""
        for para in re.split(r"\n+", normalized):
            para = para.strip()
            if not para:
                continue
            if len(para) <= 1100:
                if buf and len(buf) + len(para) + 1 > 1100:
                    chunks.append(buf)
                    buf = para
                else:
                    buf = f"{buf}\n{para}".strip() if buf else para
            else:
                if buf:
                    chunks.append(buf)
                    buf = ""
                for s in re.split(r"(?<=[.!?])\s+", para):
                    if len(buf) + len(s) + 1 > 1100:
                        if buf:
                            chunks.append(buf)
                        buf = s[:1100]
                    else:
                        buf = f"{buf} {s}".strip() if buf else s
        if buf:
            chunks.append(buf)

        translated_parts = [self._translate_chunk(c) for c in chunks]
        translated = "\n".join(p for p in translated_parts if p).strip() or normalized

        self._cache_set(cleaned, (translated, idioms))
        return {
            "original": cleaned,
            "translated": translated,
            "was_translated": True,
            "vn_idioms_matched": idioms,
        }

    def translate_batch(self, texts: Sequence[str], max_workers: int = 6) -> List[Dict[str, Any]]:
        """Translate a batch of Vietnamese financial headlines concurrently."""
        if not texts:
            return []
        results: List[Optional[Dict[str, Any]]] = [None] * len(texts)
        with ThreadPoolExecutor(max_workers=min(max_workers, len(texts))) as pool:
            futs = {pool.submit(self.translate_vi_to_en, t): idx for idx, t in enumerate(texts)}
            for fut, idx in list(futs.items()):
                try:
                    results[idx] = fut.result()
                except Exception:
                    results[idx] = {
                        "original": texts[idx],
                        "translated": texts[idx],
                        "was_translated": False,
                        "vn_idioms_matched": [],
                    }
        return [r for r in results if r is not None]


# Module-level shared translator singleton (shares LRU cache across API & News)
DEFAULT_VN_TRANSLATOR = VietnameseTranslator()
