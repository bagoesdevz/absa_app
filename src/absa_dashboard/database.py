from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

import pandas as pd

from .config import DEFAULT_DB_PATH
from .nlp import analyze_review, anonymize_reviewer


IMPORT_COLUMN_ALIASES: dict[str, set[str]] = {
    "review_id": {"id", "review_id", "id_review", "reviewid", "google_review_id"},
    "review_text": {
        "review_text", "review", "text", "ulasan", "isi_ulasan", "komentar",
        "comment", "content", "feedback", "review_content",
    },
    "rating": {"rating", "rate", "score", "star", "stars", "bintang", "star_rating"},
    "review_date": {
        "review_date", "date", "tanggal", "tanggal_ulasan", "waktu", "create_time",
        "created_at", "published_at",
    },
    "update_time": {"update_time", "updated_at", "tanggal_update", "last_modified"},
    "source": {"source", "sumber", "platform"},
    "reviewer_name": {"reviewer_name", "reviewer", "nama", "nama_reviewer", "author", "user_name"},
    "aspect_label": {"aspect_label", "aspect", "aspek", "label_aspek"},
    "sentiment_label": {"sentiment_label", "sentiment", "sentimen", "label_sentimen"},
}


SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    google_review_id TEXT UNIQUE,
    reviewer_name_hash TEXT NOT NULL,
    rating INTEGER,
    review_text TEXT NOT NULL,
    manual_aspect_label TEXT,
    manual_sentiment_label TEXT,
    original_language TEXT DEFAULT 'id',
    create_time TEXT,
    update_time TEXT,
    source TEXT DEFAULT 'manual import',
    raw_json TEXT,
    processed_status TEXT DEFAULT 'pending',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS analysis_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    review_id INTEGER NOT NULL,
    aspect TEXT NOT NULL,
    sentiment TEXT NOT NULL,
    confidence_score REAL,
    keywords_detected TEXT,
    cleaned_text TEXT,
    model_version TEXT DEFAULT 'heuristic-v1',
    analyzed_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(review_id) REFERENCES reviews(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS model_evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    feature_selection TEXT NOT NULL,
    top_k_features INTEGER,
    accuracy REAL,
    precision_macro REAL,
    recall_macro REAL,
    f1_macro REAL,
    confusion_matrix TEXT,
    training_data_size INTEGER,
    test_data_size INTEGER,
    top_features TEXT,
    evaluated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS sync_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sync_type TEXT NOT NULL,
    status TEXT NOT NULL,
    records_seen INTEGER DEFAULT 0,
    records_inserted INTEGER DEFAULT 0,
    records_updated INTEGER DEFAULT 0,
    message TEXT,
    started_at TEXT DEFAULT CURRENT_TIMESTAMP,
    finished_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS app_users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'viewer',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_reviews_create_time ON reviews(create_time);
CREATE INDEX IF NOT EXISTS idx_reviews_status ON reviews(processed_status);
CREATE INDEX IF NOT EXISTS idx_analysis_aspect ON analysis_results(aspect);
CREATE INDEX IF NOT EXISTS idx_analysis_sentiment ON analysis_results(sentiment);
"""


@contextmanager
def connect(db_path: str | Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)
        conn.execute(
            """
            INSERT OR IGNORE INTO app_users (username, password, role)
            VALUES ('admin', 'admin123', 'admin')
            """
        )


def _safe_int(value: object) -> int | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalize_column_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _reshape_repeated_review_blocks(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    review_aliases = IMPORT_COLUMN_ALIASES["review_text"]
    for row_position in range(min(len(df), 10)):
        row = df.iloc[row_position]
        review_positions = [
            position
            for position, value in enumerate(row)
            if _normalize_column_name(value) in review_aliases
        ]
        if len(review_positions) < 2:
            continue

        blocks: list[pd.DataFrame] = []
        for block_number, review_position in enumerate(review_positions, start=1):
            if review_position < 1 or review_position + 1 >= len(df.columns):
                continue
            data = df.iloc[row_position + 1 :].copy()
            rating = pd.to_numeric(data.iloc[:, review_position - 1], errors="coerce").ffill()
            review_text = data.iloc[:, review_position]
            review_date = data.iloc[:, review_position + 1]
            if review_position >= 2:
                raw_id = data.iloc[:, review_position - 2]
            else:
                raw_id = pd.Series(index=data.index, dtype="object")

            block = pd.DataFrame(
                {
                    "review_id": [
                        f"historical-b{block_number}-{str(value).strip()}"
                        if pd.notna(value) and str(value).strip()
                        else ""
                        for value in raw_id
                    ],
                    "review_text": review_text,
                    "rating": rating,
                    "review_date": review_date,
                    "source": "historical CSV",
                }
            )
            block = block[block["review_text"].notna()]
            block = block[block["review_text"].astype(str).str.strip().ne("")]
            blocks.append(block)

        if blocks:
            return pd.concat(blocks, ignore_index=True), True
    return df, False


def _normalize_review_date(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    normalized = text.lower()
    normalized = re.sub(r"\btaun\b", "tahun", normalized)
    normalized = re.sub(r"\bbuan\b", "bulan", normalized)
    normalized = re.sub(r"\bmingu\b", "minggu", normalized)
    shorthand = {"sehari": "1 hari", "seminggu": "1 minggu", "sebulan": "1 bulan", "setahun": "1 tahun"}
    normalized = shorthand.get(normalized, normalized)
    matches = re.findall(r"(\d+)\s*(menit|jam|hari|minggu|bulan|tahun)", normalized)
    if not matches:
        return text

    now = pd.Timestamp(datetime.now()).normalize()
    for amount_text, unit in matches:
        amount = int(amount_text)
        offsets = {
            "menit": pd.Timedelta(minutes=amount),
            "jam": pd.Timedelta(hours=amount),
            "hari": pd.Timedelta(days=amount),
            "minggu": pd.Timedelta(weeks=amount),
            "bulan": pd.DateOffset(months=amount),
            "tahun": pd.DateOffset(years=amount),
        }
        now -= offsets[unit]
    return now.date().isoformat()


def normalize_import_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    df, reshaped = _reshape_repeated_review_blocks(df)
    if reshaped:
        return df, {
            "review_id": "repeated id blocks",
            "review_text": "repeated review blocks",
            "rating": "repeated rating blocks",
            "review_date": "repeated tanggal blocks",
        }

    normalized_columns = {column: _normalize_column_name(column) for column in df.columns}
    rename_map: dict[str, str] = {}
    detected: dict[str, str] = {}

    for canonical, aliases in IMPORT_COLUMN_ALIASES.items():
        for original, normalized in normalized_columns.items():
            if normalized in aliases:
                rename_map[original] = canonical
                detected[canonical] = str(original)
                break

    normalized_df = df.rename(columns=rename_map).copy()
    if "review_text" not in normalized_df.columns:
        available = ", ".join(str(column) for column in df.columns)
        raise ValueError(
            "Kolom teks ulasan tidak ditemukan. Gunakan salah satu nama seperti "
            f"review_text, review, ulasan, komentar, atau feedback. Kolom tersedia: {available}"
        )
    return normalized_df, detected


def upsert_review(conn: sqlite3.Connection, row: dict) -> tuple[int, bool, bool]:
    google_review_id = str(row.get("google_review_id") or row.get("review_id") or "").strip()
    if not google_review_id:
        google_review_id = anonymize_reviewer(
            f"{row.get('review_text', '')}-{row.get('review_date', '')}-{row.get('rating', '')}"
        )

    reviewer_hash = row.get("reviewer_name_hash") or anonymize_reviewer(row.get("reviewer_name"))
    review_text = str(row.get("review_text") or row.get("text") or "").strip()
    rating = _safe_int(row.get("rating"))
    manual_aspect_label = str(row.get("aspect_label") or row.get("manual_aspect_label") or "").strip() or None
    manual_sentiment_label = (
        str(row.get("sentiment_label") or row.get("manual_sentiment_label") or "").strip().lower() or None
    )
    create_time = _normalize_review_date(row.get("create_time") or row.get("review_date") or "")
    update_time = _normalize_review_date(row.get("update_time") or create_time)
    source = str(row.get("source") or "manual import")
    raw_json = row.get("raw_json")
    if isinstance(raw_json, (dict, list)):
        raw_json = json.dumps(raw_json, ensure_ascii=False)

    existing = conn.execute(
        """
        SELECT id, rating, review_text, manual_aspect_label, manual_sentiment_label,
               create_time, update_time, source, raw_json
        FROM reviews
        WHERE google_review_id = ?
        """,
        (google_review_id,),
    ).fetchone()

    if existing:
        merged = {
            "rating": rating if rating is not None else existing["rating"],
            "review_text": review_text or existing["review_text"],
            "manual_aspect_label": manual_aspect_label or existing["manual_aspect_label"],
            "manual_sentiment_label": manual_sentiment_label or existing["manual_sentiment_label"],
            "create_time": create_time or existing["create_time"],
            "update_time": update_time or existing["update_time"],
            "source": source or existing["source"],
            "raw_json": raw_json or existing["raw_json"],
        }
        changed = any(merged[field] != existing[field] for field in merged)
        if changed:
            conn.execute(
                """
                UPDATE reviews
                SET rating = ?, review_text = ?, manual_aspect_label = ?,
                    manual_sentiment_label = ?, create_time = ?, update_time = ?,
                    source = ?, raw_json = ?, processed_status = 'pending',
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (
                    merged["rating"],
                    merged["review_text"],
                    merged["manual_aspect_label"],
                    merged["manual_sentiment_label"],
                    merged["create_time"],
                    merged["update_time"],
                    merged["source"],
                    merged["raw_json"],
                    existing["id"],
                ),
            )
        return int(existing["id"]), False, changed

    cursor = conn.execute(
        """
            INSERT INTO reviews (
                google_review_id, reviewer_name_hash, rating, review_text,
                manual_aspect_label, manual_sentiment_label,
                create_time, update_time, source, raw_json, processed_status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')
        """,
        (
            google_review_id,
            reviewer_hash,
            rating,
            review_text,
            manual_aspect_label,
            manual_sentiment_label,
            create_time,
            update_time,
            source,
            raw_json,
        ),
    )
    return int(cursor.lastrowid), True, False


def import_reviews_frame(df: pd.DataFrame, db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, int]:
    init_db(db_path)
    df, _ = normalize_import_frame(df)
    inserted = 0
    updated = 0
    seen = 0
    with connect(db_path) as conn:
        for row in df.fillna("").to_dict(orient="records"):
            if not str(row.get("review_text") or "").strip():
                continue
            seen += 1
            _, is_new, is_updated = upsert_review(conn, row)
            inserted += int(is_new)
            updated += int(is_updated)
        conn.execute(
            """
            INSERT INTO sync_logs (
                sync_type, status, records_seen, records_inserted, records_updated, message
            )
            VALUES ('manual_import', 'success', ?, ?, ?, ?)
            """,
            (
                seen,
                inserted,
                updated,
                f"Imported {inserted} new reviews and updated {updated} existing reviews.",
            ),
        )
    analyze_pending_reviews(db_path)
    return {"seen": seen, "inserted": inserted, "updated": updated, "skipped": seen - inserted - updated}


def analyze_pending_reviews(db_path: str | Path = DEFAULT_DB_PATH) -> int:
    init_db(db_path)
    processed = 0
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, review_text, rating
            FROM reviews
            WHERE processed_status IN ('pending', 'failed')
            ORDER BY create_time DESC, id DESC
            """
        ).fetchall()
        for row in rows:
            try:
                conn.execute("DELETE FROM analysis_results WHERE review_id = ?", (row["id"],))
                for result in analyze_review(row["review_text"], row["rating"]):
                    conn.execute(
                        """
                        INSERT INTO analysis_results (
                            review_id, aspect, sentiment, confidence_score,
                            keywords_detected, cleaned_text
                        )
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            row["id"],
                            result.aspect,
                            result.sentiment,
                            result.confidence_score,
                            json.dumps(result.keywords_detected, ensure_ascii=False),
                            result.cleaned_text,
                        ),
                    )
                conn.execute(
                    """
                    UPDATE reviews
                    SET processed_status = 'processed', updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (row["id"],),
                )
                processed += 1
            except Exception as exc:  # pragma: no cover - defensive logging
                conn.execute(
                    """
                    UPDATE reviews
                    SET processed_status = 'failed', updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (row["id"],),
                )
                conn.execute(
                    """
                    INSERT INTO sync_logs (sync_type, status, message)
                    VALUES ('analysis', 'failed', ?)
                    """,
                    (str(exc),),
                )
    return processed


def load_reviews(db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    init_db(db_path)
    query = """
        SELECT
            r.id,
            r.google_review_id,
            r.rating,
            r.review_text,
            r.manual_aspect_label,
            r.manual_sentiment_label,
            r.create_time,
            r.update_time,
            r.source,
            r.processed_status,
            a.aspect,
            a.sentiment,
            a.confidence_score,
            a.keywords_detected,
            a.cleaned_text,
            a.model_version,
            a.analyzed_at
        FROM reviews r
        LEFT JOIN analysis_results a ON a.review_id = r.id
        ORDER BY COALESCE(r.create_time, r.created_at) DESC, r.id DESC
    """
    with connect(db_path) as conn:
        return pd.read_sql_query(query, conn)


def load_sync_logs(db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    init_db(db_path)
    with connect(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM sync_logs ORDER BY started_at DESC, id DESC LIMIT 100",
            conn,
        )


def save_model_evaluation(payload: dict, db_path: str | Path = DEFAULT_DB_PATH) -> None:
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO model_evaluations (
                model_name, model_version, feature_selection, top_k_features,
                accuracy, precision_macro, recall_macro, f1_macro, confusion_matrix,
                training_data_size, test_data_size, top_features
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload["model_name"],
                payload["model_version"],
                payload["feature_selection"],
                payload.get("top_k_features"),
                payload["accuracy"],
                payload["precision_macro"],
                payload["recall_macro"],
                payload["f1_macro"],
                json.dumps(payload["confusion_matrix"]),
                payload["training_data_size"],
                payload["test_data_size"],
                json.dumps(payload.get("top_features", []), ensure_ascii=False),
            ),
        )


def load_model_evaluations(db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    init_db(db_path)
    with connect(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM model_evaluations ORDER BY evaluated_at DESC, id DESC",
            conn,
        )
