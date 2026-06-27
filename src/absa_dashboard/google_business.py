from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterator

import requests

from .config import Settings, load_settings
from .database import analyze_pending_reviews, connect, init_db, upsert_review


GOOGLE_BUSINESS_API_BASE = "https://mybusiness.googleapis.com/v4"


@dataclass(frozen=True)
class SyncResult:
    status: str
    records_seen: int = 0
    records_inserted: int = 0
    records_updated: int = 0
    message: str = ""


class GoogleBusinessProfileClient:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or load_settings()

    @property
    def is_configured(self) -> bool:
        return bool(
            self.settings.google_access_token
            and self.settings.google_account_id
            and self.settings.google_location_id
        )

    def iter_reviews(self) -> Iterator[dict]:
        if not self.is_configured:
            raise RuntimeError(
                "GBP_ACCOUNT_ID, GBP_LOCATION_ID, dan GBP_ACCESS_TOKEN harus diisi sebelum sync API."
            )

        page_token = None
        headers = {"Authorization": f"Bearer {self.settings.google_access_token}"}
        location = f"accounts/{self.settings.google_account_id}/locations/{self.settings.google_location_id}"
        url = f"{GOOGLE_BUSINESS_API_BASE}/{location}/reviews"

        while True:
            params = {"pageSize": 50}
            if page_token:
                params["pageToken"] = page_token
            response = requests.get(url, headers=headers, params=params, timeout=30)
            response.raise_for_status()
            payload = response.json()
            for review in payload.get("reviews", []):
                yield review
            page_token = payload.get("nextPageToken")
            if not page_token:
                break


def _map_google_review(review: dict) -> dict:
    reviewer = review.get("reviewer", {})
    comment = review.get("comment", "")
    rating_map = {
        "ONE": 1,
        "TWO": 2,
        "THREE": 3,
        "FOUR": 4,
        "FIVE": 5,
    }
    return {
        "google_review_id": review.get("reviewId") or review.get("name"),
        "reviewer_name": reviewer.get("displayName"),
        "rating": rating_map.get(str(review.get("starRating", "")).upper()),
        "review_text": comment,
        "create_time": review.get("createTime"),
        "update_time": review.get("updateTime"),
        "source": "Google Business Profile API",
        "raw_json": json.dumps(review, ensure_ascii=False),
    }


def sync_google_reviews(db_path, client: GoogleBusinessProfileClient | None = None) -> SyncResult:
    init_db(db_path)
    client = client or GoogleBusinessProfileClient()
    seen = inserted = updated = 0
    try:
        with connect(db_path) as conn:
            for review in client.iter_reviews():
                seen += 1
                _, is_new, is_updated = upsert_review(conn, _map_google_review(review))
                inserted += int(is_new)
                updated += int(is_updated)
            conn.execute(
                """
                INSERT INTO sync_logs (
                    sync_type, status, records_seen, records_inserted,
                    records_updated, message
                )
                VALUES ('google_business_profile', 'success', ?, ?, ?, ?)
                """,
                (seen, inserted, updated, "Google Business Profile sync completed."),
            )
        analyze_pending_reviews(db_path)
        return SyncResult("success", seen, inserted, updated, "Sync selesai.")
    except Exception as exc:
        with connect(db_path) as conn:
            conn.execute(
                """
                INSERT INTO sync_logs (sync_type, status, records_seen, records_inserted, records_updated, message)
                VALUES ('google_business_profile', 'failed', ?, ?, ?, ?)
                """,
                (seen, inserted, updated, str(exc)),
            )
        return SyncResult("failed", seen, inserted, updated, str(exc))
