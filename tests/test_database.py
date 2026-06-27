import pandas as pd

from absa_dashboard.database import import_reviews_frame, load_reviews
from absa_dashboard.modeling import labeled_dataset


def test_import_reviews_frame_creates_analysis_rows(tmp_path):
    db_path = tmp_path / "absa.db"
    df = pd.DataFrame(
        [
            {
                "review_id": "T001",
                "review_text": "Dokternya ramah dan ruang tunggu bersih.",
                "rating": 5,
                "review_date": "2026-01-01",
                "sentiment_label": "positif",
            }
        ]
    )
    result = import_reviews_frame(df, db_path)
    reviews = load_reviews(db_path)
    assert result["inserted"] == 1
    assert not reviews.empty
    assert {"Dokter", "Fasilitas & Ruangan", "Kebersihan"} & set(reviews["aspect"])


def test_import_accepts_indonesian_column_aliases(tmp_path):
    db_path = tmp_path / "aliases.db"
    df = pd.DataFrame(
        [
            {
                "ID Review": "A001",
                "Ulasan": "Pelayanan dokter sangat ramah.",
                "Bintang": 5,
                "Tanggal": "2026-06-20",
                "Sentimen": "positif",
            }
        ]
    )
    result = import_reviews_frame(df, db_path)
    reviews = load_reviews(db_path)
    assert result == {"seen": 1, "inserted": 1, "updated": 0, "skipped": 0}
    assert reviews.iloc[0]["review_text"] == "Pelayanan dokter sangat ramah."
    assert reviews.iloc[0]["manual_sentiment_label"] == "positif"


def test_import_updates_existing_review_without_new_update_time(tmp_path):
    db_path = tmp_path / "updates.db"
    original = pd.DataFrame(
        [{"review_id": "U001", "review_text": "Dokter ramah.", "rating": 5, "review_date": "2026-06-20"}]
    )
    changed = pd.DataFrame(
        [{"review_id": "U001", "review_text": "Dokter tidak ramah.", "rating": 1, "review_date": "2026-06-20"}]
    )

    import_reviews_frame(original, db_path)
    result = import_reviews_frame(changed, db_path)
    reviews = load_reviews(db_path)

    assert result == {"seen": 1, "inserted": 0, "updated": 1, "skipped": 0}
    assert reviews.iloc[0]["review_text"] == "Dokter tidak ramah."
    assert reviews.iloc[0]["rating"] == 1
    assert set(reviews["sentiment"]) == {"negatif"}


def test_import_reshapes_repeated_side_by_side_tables(tmp_path):
    db_path = tmp_path / "repeated-blocks.db"
    frame = pd.DataFrame(
        [
            ["id", "rating", "review", "tanggal", None, "id", "rating", "review", "tanggal"],
            [1, 5, "Dokter ramah.", "1 bulan", None, None, 4, "Perawat baik.", "2 bulan"],
            [None, None, "Ruangan bersih.", "3 minggu", None, None, None, "Obat tersedia.", "4 bulan"],
        ],
        columns=["Hospital", "Unnamed: 1", "Unnamed: 2", "Unnamed: 3", "Unnamed: 4", "Unnamed: 5", "Unnamed: 6", "Unnamed: 7", "Unnamed: 8"],
    )

    result = import_reviews_frame(frame, db_path)
    reviews = load_reviews(db_path).drop_duplicates("id")

    assert result["seen"] == 4
    assert result["inserted"] == 4
    assert set(reviews["rating"]) == {4, 5}
    assert reviews["create_time"].str.match(r"\d{4}-\d{2}-\d{2}").all()


def test_modeling_uses_analysis_sentiment_when_manual_label_missing(tmp_path):
    db_path = tmp_path / "model-fallback.db"
    df = pd.DataFrame(
        [
            {"review_id": "M001", "review_text": "Dokter ramah dan pelayanan cepat.", "rating": 5},
            {"review_id": "M002", "review_text": "Antre pendaftaran lama dan petugas tidak ramah.", "rating": 1},
        ]
    )

    import_reviews_frame(df, db_path)
    labeled = labeled_dataset(db_path)

    assert set(labeled["label"]) == {"positif", "negatif"}
    assert len(labeled) == 2
