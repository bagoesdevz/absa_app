from klasifikai_pro.nlp import (
    build_action_plan,
    clean_text,
    detect_column_mapping,
    preprocess_rows,
    random_over_sampling,
)
from klasifikai_pro.comparison import compare_sentence, train_comparison_session


def test_detect_column_mapping_uses_prd_aliases():
    mapping = detect_column_mapping(["Nama", "Ulasan", "Sentimen Manual"])
    assert mapping == {"text": "Ulasan", "label": "Sentimen Manual"}


def test_clean_text_removes_extended_stopwords_and_html():
    assert clean_text("Rumah sakit daerah Pasuruan<br> dokternya ramah") == "dokternya ramah"


def test_random_over_sampling_matches_positive_count():
    rows = [
        {"id": "p1", "sentiment": "positif"},
        {"id": "p2", "sentiment": "positif"},
        {"id": "n1", "sentiment": "negatif"},
        {"id": "z1", "sentiment": "netral"},
    ]
    balanced = random_over_sampling(rows)
    counts = {label: sum(1 for row in balanced if row["sentiment"] == label) for label in ["positif", "netral", "negatif"]}
    assert counts == {"positif": 2, "netral": 2, "negatif": 2}


def test_preprocess_rows_returns_keywords_and_balanced_counts():
    rows = [
        {"Ulasan": "Dokter ramah dan pelayanan cepat", "Sentimen": "positif"},
        {"Ulasan": "Perawat baik dan ruangan bersih", "Sentimen": "positif"},
        {"Ulasan": "Antre pendaftaran lama", "Sentimen": "negatif"},
        {"Ulasan": "Fasilitas cukup biasa", "Sentimen": "netral"},
    ]
    result = preprocess_rows(rows, "Ulasan", "Sentimen", apply_ros=True)
    assert result["counts_after"] == {"positif": 2, "netral": 2, "negatif": 2}
    assert result["rows"][0]["aspect"] == "Dokter"
    assert set(result["keywords"]) == {"positif", "netral", "negatif"}


def test_action_plan_mentions_negative_focus():
    plan = build_action_plan("Administrasi", ["antre", "lama"])
    assert "Administrasi" in plan
    assert "antre" in plan


def test_comparison_session_returns_two_local_model_results():
    processed = preprocess_rows(
        [
            {"Ulasan": "Dokter ramah dan cepat", "Sentimen": "positif"},
            {"Ulasan": "Pelayanan dokter baik", "Sentimen": "positif"},
            {"Ulasan": "Antre administrasi lama", "Sentimen": "negatif"},
            {"Ulasan": "Pendaftaran lambat dan ribet", "Sentimen": "negatif"},
            {"Ulasan": "Fasilitas cukup biasa", "Sentimen": "netral"},
            {"Ulasan": "Ruangan standar", "Sentimen": "netral"},
        ],
        "Ulasan",
        "Sentimen",
        apply_ros=True,
    )
    training = train_comparison_session(processed["rows"])
    result = compare_sentence(training["model_id"], "Dokter tidak ramah tapi ruangannya bersih")

    assert set(result) >= {"naive_bayes", "indobert", "model_id"}
    assert result["naive_bayes"]["model"] == "Naive Bayes + Chi-Square"
    assert result["indobert"]["model"] == "IndoBERT ABSA Lokal"
    assert result["naive_bayes"]["sentiment"] in {"positif", "netral", "negatif"}
    assert result["indobert"]["sentiment"] in {"positif", "netral", "negatif"}
    assert isinstance(result["naive_bayes"]["trigger_keywords"], list)
    assert result["naive_bayes"]["mathematical_logic"]
    assert isinstance(result["indobert"]["context_phrases"], list)
    assert result["indobert"]["contextual_logic"]
