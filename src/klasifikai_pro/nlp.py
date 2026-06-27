from __future__ import annotations

import html
import random
import re
from collections import Counter, defaultdict
from typing import Any

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import chi2


SENTIMENTS = ("positif", "netral", "negatif")

TEXT_COLUMN_HINTS = {"review", "text", "ulasan", "komentar", "feedback", "content", "isi_ulasan"}
LABEL_COLUMN_HINTS = {"label", "sentimen", "sentiment", "score", "rating", "bintang"}

ASPECT_KEYWORDS: dict[str, list[str]] = {
    "Dokter": ["dokter", "spesialis", "diagnosa", "diagnosis", "periksa", "resep", "konsultasi"],
    "Perawat": ["perawat", "suster", "rawat", "infus", "suntik", "jaga", "respons", "respon"],
    "Fasilitas": ["fasilitas", "ruangan", "kamar", "toilet", "parkir", "kursi", "ac", "mushola", "ranjang"],
    "Makanan": ["makanan", "makan", "menu", "rasa", "porsi", "dapur", "sarapan"],
    "Administrasi": ["daftar", "pendaftaran", "loket", "administrasi", "bpjs", "rujukan", "antri", "antre"],
    "Farmasi": ["obat", "farmasi", "apotek", "resep", "stok", "tebus"],
    "Kebersihan": ["bersih", "kotor", "bau", "sampah", "lantai", "jorok"],
    "Biaya": ["biaya", "bayar", "kasir", "mahal", "murah", "gratis"],
}

POSITIVE_WORDS = {
    "baik",
    "bagus",
    "bersih",
    "cepat",
    "jelas",
    "mantap",
    "murah",
    "nyaman",
    "puas",
    "ramah",
    "rapi",
    "responsif",
    "sabar",
    "sigap",
    "terbantu",
}

NEGATIVE_WORDS = {
    "bau",
    "berbelit",
    "buruk",
    "capek",
    "kecewa",
    "kotor",
    "lama",
    "lambat",
    "mahal",
    "marah",
    "parah",
    "ribet",
    "susah",
    "menunggu",
    "antri",
    "antre",
}

STOPWORDS = {
    "ada",
    "adalah",
    "akan",
    "aku",
    "anda",
    "atau",
    "bagaimana",
    "bagi",
    "banyak",
    "baru",
    "begitu",
    "belum",
    "bisa",
    "dan",
    "dari",
    "dengan",
    "di",
    "dia",
    "ini",
    "itu",
    "jadi",
    "juga",
    "kalau",
    "kami",
    "karena",
    "ke",
    "kita",
    "lagi",
    "lebih",
    "maka",
    "mereka",
    "nya",
    "oleh",
    "pada",
    "saja",
    "saya",
    "sebagai",
    "seperti",
    "sudah",
    "supaya",
    "tapi",
    "telah",
    "untuk",
    "yang",
    "rumah",
    "sakit",
    "daerah",
    "kota",
    "pasuruan",
    "rs",
    "rsud",
    "tempat",
    "orang",
    "pasien",
}

SLANG = {
    "ga": "tidak",
    "gak": "tidak",
    "gk": "tidak",
    "nggak": "tidak",
    "tdk": "tidak",
    "bgt": "banget",
    "yg": "yang",
    "dgn": "dengan",
    "dok": "dokter",
    "suster": "perawat",
}

TAG_PATTERN = re.compile(r"<br\s*/?>|</?[^>]+>", re.IGNORECASE)
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
NON_WORD_PATTERN = re.compile(r"[^a-zA-Z0-9\s]+")
SPACE_PATTERN = re.compile(r"\s+")


def normalize_column_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def detect_column_mapping(columns: list[str]) -> dict[str, str | None]:
    normalized = {column: normalize_column_name(column) for column in columns}
    text_column = next(
        (column for column, name in normalized.items() if any(hint in name for hint in TEXT_COLUMN_HINTS)),
        None,
    )
    label_column = next(
        (column for column, name in normalized.items() if any(hint in name for hint in LABEL_COLUMN_HINTS)),
        None,
    )
    return {"text": text_column, "label": label_column}


def strip_review_markup(text: Any) -> str:
    without_tags = TAG_PATTERN.sub(" ", str(text or ""))
    return html.unescape(without_tags)


def clean_text(text: Any, remove_stopwords: bool = True) -> str:
    text = strip_review_markup(text).lower()
    text = URL_PATTERN.sub(" ", text)
    text = NON_WORD_PATTERN.sub(" ", text)
    tokens = [SLANG.get(token, token) for token in SPACE_PATTERN.sub(" ", text).strip().split()]
    if remove_stopwords:
        tokens = [token for token in tokens if token not in STOPWORDS and len(token) > 1]
    return " ".join(tokens)


def infer_aspect(text: str) -> str:
    cleaned = f" {clean_text(text, remove_stopwords=False)} "
    scores: dict[str, int] = {}
    for aspect, keywords in ASPECT_KEYWORDS.items():
        scores[aspect] = sum(1 for keyword in keywords if f" {clean_text(keyword, False)} " in cleaned)
    best_aspect, best_score = max(scores.items(), key=lambda item: item[1])
    return best_aspect if best_score else "Layanan Umum"


def normalize_sentiment(value: Any, text: str = "") -> str:
    raw = str(value or "").strip().lower()
    if raw in SENTIMENTS:
        return raw
    if raw in {"positive", "pos", "baik", "puas", "5", "4"}:
        return "positif"
    if raw in {"negative", "neg", "buruk", "keluhan", "1", "2"}:
        return "negatif"
    if raw in {"neutral", "neu", "biasa", "cukup", "3"}:
        return "netral"
    return heuristic_sentiment(text)


def heuristic_sentiment(text: str) -> str:
    cleaned = f" {clean_text(text, remove_stopwords=False)} "
    positive = sum(1 for word in POSITIVE_WORDS if f" {word} " in cleaned)
    negative = sum(1 for word in NEGATIVE_WORDS if f" {word} " in cleaned)
    for word in POSITIVE_WORDS:
        if f" tidak {word} " in cleaned:
            negative += 2
            positive = max(0, positive - 1)
    if positive > negative:
        return "positif"
    if negative > positive:
        return "negatif"
    return "netral"


def preprocess_rows(
    rows: list[dict[str, Any]],
    text_column: str,
    label_column: str | None = None,
    apply_ros: bool = True,
) -> dict[str, Any]:
    processed = []
    for index, row in enumerate(rows):
        review_text = strip_review_markup(row.get(text_column, ""))
        if not review_text.strip():
            continue
        label_value = row.get(label_column, "") if label_column else ""
        sentiment = normalize_sentiment(label_value, review_text)
        processed.append(
            {
                "id": row.get("id") or row.get("review_id") or f"R{index + 1:04d}",
                "review_text": review_text,
                "cleaned_text": clean_text(review_text),
                "sentiment": sentiment,
                "aspect": infer_aspect(review_text),
                "source": "import",
            }
        )

    before_counts = dict(Counter(item["sentiment"] for item in processed))
    balanced = random_over_sampling(processed) if apply_ros else processed
    after_counts = dict(Counter(item["sentiment"] for item in balanced))
    keywords = chi_square_keywords(balanced)

    return {
        "rows": balanced,
        "counts_before": {sentiment: before_counts.get(sentiment, 0) for sentiment in SENTIMENTS},
        "counts_after": {sentiment: after_counts.get(sentiment, 0) for sentiment in SENTIMENTS},
        "keywords": keywords,
    }


def random_over_sampling(rows: list[dict[str, Any]], seed: int = 42) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["sentiment"]].append(row)
    if not groups:
        return []

    positive_target = len(groups.get("positif", []))
    target = positive_target or max(len(group) for group in groups.values())
    rng = random.Random(seed)
    balanced: list[dict[str, Any]] = []
    for sentiment in SENTIMENTS:
        group = groups.get(sentiment, [])
        balanced.extend(group)
        if not group or len(group) >= target:
            continue
        for duplicate_index in range(target - len(group)):
            clone = dict(rng.choice(group))
            clone["id"] = f"{clone['id']}-ros-{duplicate_index + 1}"
            clone["source"] = "ros"
            balanced.append(clone)
    return balanced


def chi_square_keywords(rows: list[dict[str, Any]], top_n: int = 12) -> dict[str, list[dict[str, Any]]]:
    documents = [row["cleaned_text"] for row in rows if row.get("cleaned_text")]
    labels = [row["sentiment"] for row in rows if row.get("cleaned_text")]
    empty = {sentiment: [] for sentiment in SENTIMENTS}
    if len(documents) < 3 or len(set(labels)) < 2:
        return empty

    vectorizer = CountVectorizer(ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(documents)
    feature_names = vectorizer.get_feature_names_out()
    result: dict[str, list[dict[str, Any]]] = {}
    for sentiment in SENTIMENTS:
        binary_target = [1 if label == sentiment else 0 for label in labels]
        if len(set(binary_target)) < 2:
            result[sentiment] = []
            continue
        scores, _ = chi2(matrix, binary_target)
        ranked = sorted(zip(feature_names, scores, strict=False), key=lambda item: item[1], reverse=True)
        result[sentiment] = [
            {"term": term, "score": round(float(score), 3), "sentiment": sentiment}
            for term, score in ranked[:top_n]
        ]
    return result


def build_action_plan(aspect: str, negative_keywords: list[str]) -> str:
    if not negative_keywords:
        return (
            f"Prioritaskan audit cepat pada aspek {aspect}. Ambil 10 sampel ulasan terbaru, "
            "validasi penyebab utama bersama kepala unit, lalu tetapkan satu indikator perbaikan mingguan."
        )
    focus = ", ".join(negative_keywords[:4])
    return (
        f"Fokus perbaikan aspek {aspect} pada isu {focus}. Bentuk tindakan 7 hari: cek SOP titik layanan terkait, "
        "tugaskan PIC harian, ukur ulang keluhan dengan kata kunci yang sama, dan eskalasikan bila tren negatif tidak turun."
    )

