"""中英混合分詞器與術語正規化模組（純 Python 標準函式庫，無外部相依）。"""

from __future__ import annotations

import re
from typing import Dict, List, Set

# 常見中文停用詞（避免拉低關鍵實體的 IDF 權重）
CHINESE_STOPWORDS: Set[str] = {
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一個",
    "上", "也", "很", "到", "說", "要", "去", "你", "會", "著", "沒有", "看", "好",
    "自己", "這", "那", "請問", "什麼", "甚麼", "哪些", "哪個", "哪裡", "如何", "怎麼",
    "多少", "幾", "嗎", "呢", "吧", "啊", "與", "及", "或", "為", "之", "於", "以",
    "由", "從", "對", "把", "被", "讓", "給", "跟", "比", "較", "最", "更", "可以",
    "是否", "能否", "需要", "應該", "必須", "如果", "若", "當", "則", "並", "且",
    "但", "而", "其", "此", "該", "各", "每", "本", "中", "內", "外", "下", "前", "後",
    "時", "間", "請", "問", "說明", "列出", "告訴", "幫", "一下", "一下嗎",
}

ENGLISH_STOPWORDS: Set[str] = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
    "and", "or", "but", "if", "then", "than", "that", "this", "these",
    "those", "it", "its", "what", "which", "who", "whom", "how", "when",
    "where", "why", "do", "does", "did", "can", "could", "should", "would",
    "will", "may", "might", "must", "about", "into", "over", "after",
}

# 領域同義詞正規化映射（提升跨用語召回率）
SYNONYM_MAP: Dict[str, str] = {
    "顯存": "vram",
    "記憶體": "記憶體",
    "價錢": "費率",
    "價格": "費率",
    "費用": "費率",
    "定價": "費率",
    "收費": "費率",
    "重排": "rerank",
    "重排序": "rerank",
    "向量庫": "向量資料庫",
    "無向量": "embedding-free",
    "去識別": "pii",
    "個資": "敏感個資",
    "停權": "暫停",
    "老師": "教授",
    "助教": "助教",
    "死線": "截止",
    "期限": "截止",
    "報錯": "錯誤代碼",
    "當機": "崩潰",
    "沒金鑰": "離線",
    "沒有key": "離線",
    "沒有api": "離線",
}

# 精確識別碼樣式（錯誤碼、課程代碼、等級、型號、環境變數、版本號、房號）
CODE_PATTERN = re.compile(
    r"(?:"
    r"ERR-[A-Z]+-\d+|"
    r"CS-\d+|"
    r"Tier-\d+|"
    r"Severity-\d+|"
    r"node-[a-z0-9]+|"
    r"L[1-4](?!\d)|"
    r"[A-Z]+_[A-Z_]+|"
    r"[A-Z]\d?-\d{3}|"
    r"v\d+\.\d+(?:\.\d+)?|"
    r"GPT-\d(?:\.\d)?[a-z]*(?:\s*mini)?|"
    r"Gemini\s*\d(?:\.\d)?\s*(?:Flash|Pro)|"
    r"Claude\s*\d(?:\.\d)?\s*Sonnet|"
    r"RTX\s*\d{4}|"
    r"A100|H100|L40S|FP16|INT4|FP8|BM25|RRF|HyDE|OCR|PII|SLA|TLS|AES-256|VRAM"
    r")",
    re.IGNORECASE,
)

ALNUM_PATTERN = re.compile(r"[a-zA-Z0-9]+(?:[-_./:][a-zA-Z0-9]+)*")
CJK_RUN_PATTERN = re.compile(r"[\u4e00-\u9fff]+")


def normalize_text(text: str) -> str:
    """基礎文字正規化（保留識別碼結構）。"""
    text = text.replace("\u3000", " ").replace("（", "(").replace("）", ")")
    return text.strip()


def extract_exact_codes(text: str) -> List[str]:
    """抽取高辨識度的專有代碼、型號、等級與技術名詞。"""
    matches = CODE_PATTERN.findall(text)
    seen: Set[str] = set()
    result: List[str] = []
    for m in matches:
        norm = re.sub(r"\s+", " ", m.strip()).lower()
        if norm and norm not in seen:
            seen.add(norm)
            result.append(norm)
    return result


def tokenize(text: str, include_bigrams: bool = True) -> List[str]:
    """中英混合分詞：保留精確代碼、英文詞彙、數字、中文單字與雙字詞。"""
    norm = normalize_text(text)
    tokens: List[str] = []

    # 1. 精確代碼與型號
    for code in extract_exact_codes(norm):
        tokens.append(code)
        compact = code.replace(" ", "")
        if compact != code:
            tokens.append(compact)

    # 2. 英文與數字 token
    for m in ALNUM_PATTERN.findall(norm):
        low = m.lower()
        if low in ENGLISH_STOPWORDS:
            continue
        if len(low) >= 2 or low.isdigit():
            tokens.append(low)

    # 3. 中文連續字串拆為 2-gram + 過濾後的 unigram + 同義詞擴展
    for run in CJK_RUN_PATTERN.findall(norm):
        for syn_k, syn_v in SYNONYM_MAP.items():
            if syn_k in run:
                tokens.append(syn_v.lower())
        chars = list(run)
        for ch in chars:
            if ch not in CHINESE_STOPWORDS:
                tokens.append(ch)
        if include_bigrams and len(chars) >= 2:
            for i in range(len(chars) - 1):
                bg = chars[i] + chars[i + 1]
                if bg not in CHINESE_STOPWORDS:
                    tokens.append(bg)
        if len(chars) >= 3:
            for i in range(len(chars) - 2):
                tg = chars[i] + chars[i + 1] + chars[i + 2]
                if tg not in CHINESE_STOPWORDS:
                    tokens.append(tg)

    return tokens


def char_ngrams(text: str, n_values=(2, 3)) -> List[str]:
    """產生字元級 N-gram，用於無 Embedding 的細粒度 TF-IDF 餘弦相似度。"""
    cleaned = re.sub(r"[\s\W_]+", "", text.lower(), flags=re.UNICODE)
    grams: List[str] = []
    for n in n_values:
        if len(cleaned) < n:
            if cleaned:
                grams.append(cleaned)
            continue
        for i in range(len(cleaned) - n + 1):
            grams.append(cleaned[i : i + n])
    return grams
