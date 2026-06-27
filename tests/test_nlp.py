from absa_dashboard.nlp import analyze_review, clean_text, detect_aspects, score_sentiment


def test_clean_text_normalizes_slang_and_repeated_chars():
    assert clean_text("Dok lamaaa bgt!!") == "dokter lamaa banget"


def test_detects_multiple_aspects():
    aspects = detect_aspects("Ruang tunggu bersih tapi antre obat lama.")
    assert "Fasilitas & Ruangan" in aspects
    assert "Kebersihan" in aspects
    assert "Obat & Farmasi" in aspects


def test_sentiment_uses_rating_and_keywords():
    sentiment, confidence = score_sentiment("Dokternya ramah dan jelas.", rating=5)
    assert sentiment == "positif"
    assert confidence > 0.6


def test_analyze_review_returns_one_row_per_aspect():
    results = analyze_review("Toilet kotor dan antre pendaftaran lama.", rating=1)
    aspects = {result.aspect for result in results}
    assert "Kebersihan" in aspects
    assert "Pendaftaran & Administrasi" in aspects
    assert all(result.sentiment == "negatif" for result in results)

