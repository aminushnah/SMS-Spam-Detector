import re

STOPWORDS = {
    "the", "a", "an", "is", "it", "to", "and", "of", "in", "i",
    "you", "for", "on", "at", "be", "this", "that", "with", "are", "was", "have",
    "has", "had", "do", "did", "not", "my", "your", "we", "our", "they", "their",
    "but", "or", "if", "so", "as", "up", "out", "me", "him", "her", "us", "by", "from",
}

CONTRACTIONS = [
    (re.compile(r"\bdon't\b"), "do not"),
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bcan't\b"), "cannot"),
    (re.compile(r"\bcannot\b"), "can not"),
    (re.compile(r"\bshouldn't\b"), "should not"),
    (re.compile(r"\bwouldn't\b"), "would not"),
    (re.compile(r"\bcouldn't\b"), "could not"),
    (re.compile(r"\bdidn't\b"), "did not"),
    (re.compile(r"\bdoesn't\b"), "does not"),
    (re.compile(r"\bhaven't\b"), "have not"),
    (re.compile(r"\bhasn't\b"), "has not"),
    (re.compile(r"\bhadn't\b"), "had not"),
    (re.compile(r"\bisn't\b"), "is not"),
    (re.compile(r"\baren't\b"), "are not"),
    (re.compile(r"\bwasn't\b"), "was not"),
    (re.compile(r"\bweren't\b"), "were not"),
    (re.compile(r"\bi'm\b"), "i am"),
    (re.compile(r"\bi've\b"), "i have"),
    (re.compile(r"\bi'll\b"), "i will"),
    (re.compile(r"\bi'd\b"), "i would"),
    (re.compile(r"\byou're\b"), "you are"),
    (re.compile(r"\byou've\b"), "you have"),
    (re.compile(r"\byou'll\b"), "you will"),
    (re.compile(r"\byou'd\b"), "you would"),
    (re.compile(r"\bwe're\b"), "we are"),
    (re.compile(r"\bwe've\b"), "we have"),
    (re.compile(r"\bwe'll\b"), "we will"),
    (re.compile(r"\bthey're\b"), "they are"),
    (re.compile(r"\bthey've\b"), "they have"),
    (re.compile(r"\bthey'll\b"), "they will"),
    (re.compile(r"\bit's\b"), "it is"),
    (re.compile(r"\bthat's\b"), "that is"),
    (re.compile(r"\bwhat's\b"), "what is"),
    (re.compile(r"\bthere's\b"), "there is"),
    (re.compile(r"\blet's\b"), "let us"),
]

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-().]{6,}\d|\b\d{5,}\b)")
GBP_RE = re.compile(r"£\s*(\d+(?:,\d{3})*(?:\.\d+)?)")
USD_RE = re.compile(r"\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)")
EUR_RE = re.compile(r"€\s*(\d+(?:,\d{3})*(?:\.\d+)?)")
CURR_SYM_RE = re.compile(r"[£$€₹]")
PUNCT_RE = re.compile(r"[^\w\s!?]")
BANG_Q_RE = re.compile(r"([!?])")


def normalize_for_lookup(text: str) -> str:
    cleaned = re.sub(r"[^\w\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def preprocess_text(text: str) -> str:
    """Clean and normalize SMS text consistently for training, testing, and live prediction."""
    s = (text or "").lower()
    for pattern, replacement in CONTRACTIONS:
        s = pattern.sub(replacement, s)

    s = URL_RE.sub(" urltoken ", s)
    s = PHONE_RE.sub(" phonetoken ", s)

    s = GBP_RE.sub(lambda m: f"{m.group(1).replace(',', '')} gbp", s)
    s = USD_RE.sub(lambda m: f"{m.group(1).replace(',', '')} usd", s)
    s = EUR_RE.sub(lambda m: f"{m.group(1).replace(',', '')} eur", s)
    s = CURR_SYM_RE.sub(" ", s)

    s = PUNCT_RE.sub(" ", s)
    s = BANG_Q_RE.sub(r" \1 ", s)

    raw_tokens = [tok for tok in s.strip().split() if tok]
    filtered = [tok for tok in raw_tokens if tok not in STOPWORDS]
    return " ".join(filtered)
