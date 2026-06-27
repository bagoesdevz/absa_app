# Klasifika.ai Pro / ABSA Healthcare Dashboard

Workspace ini berisi dua antarmuka untuk analisis **Aspect-Based Sentiment Analysis**:

- **Klasifika.ai Pro**: fullstack ringan FastAPI + HTML/JS/Tailwind untuk PRD terbaru.
- **ABSA Healthcare Dashboard**: dashboard Streamlit lama untuk monitoring review rumah sakit.

Klasifika.ai Pro memuat importer dataset CSV/XLSX, smart column mapping, browser localStorage persistence, Random Over-Sampling, keyword Chi-Square, tabel koreksi Human-in-the-Loop, drill-down aspek, action plan, dan fitur komparasi lokal head-to-head.

Fitur utama:

- Antarmuka Klasifika.ai Pro berbasis FastAPI dan frontend statis.
- Smart Dataset Importer dengan auto mapping kolom `review/text/ulasan` dan `label/sentimen/score`.
- Auto-save dataset dan cache inferensi kalimat di `localStorage` browser.
- Preprocessing Bahasa Indonesia, extended stopwords, dan Random Over-Sampling 1:1:1.
- Keyword cloud berbasis Chi-Square per kelas sentimen.
- Master Corpus table dengan pagination dan koreksi sentimen manual.
- Advanced Aspect Drill-Down berisi keluhan, apresiasi, dan AI Targeted Action Plan.
- Dual-engine sentence testing lokal: Naive Bayes + Chi-Square dibandingkan dengan adapter IndoBERT ABSA Lokal tanpa API eksternal.
- Antarmuka HealthAI dark command center berbasis prototype Stitch.
- Navigasi sidebar responsif dan kartu analitik per aspek.
- Login sederhana berbasis role.
- Import dataset CSV/XLSX dengan kolom PRD.
- Anonimisasi reviewer.
- Preprocessing teks Bahasa Indonesia dan normalisasi slang.
- Deteksi aspek layanan berbasis keyword.
- Klasifikasi sentimen fallback berbasis lexicon dan rating.
- Evaluasi model TF-IDF + Multinomial Naive Bayes.
- Eksperimen Chi-Square feature selection untuk kebutuhan paper.
- Dashboard overview, sentimen per aspek, tren waktu, review detail, dan prioritas perbaikan.
- Export Excel dan CSV.
- Stub sinkronisasi Google Business Profile API dengan log sinkronisasi.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Opsional, salin `.env.example` menjadi `.env` atau set environment variable manual:

```powershell
$env:ABSA_DB_PATH="absa_healthcare.db"
$env:GBP_ACCOUNT_ID=""
$env:GBP_LOCATION_ID=""
$env:GBP_ACCESS_TOKEN=""
```

## Menjalankan Dashboard

Klasifika.ai Pro:

```powershell
uvicorn --app-dir src klasifikai_pro.main:app --reload
```

Buka:

```text
http://127.0.0.1:8000
```

Streamlit dashboard lama:

```powershell
streamlit run app.py
```

Login default:

- Username: `admin`
- Password: `admin123`

Untuk mencoba cepat, buka tab `Import`, klik `Muat Sample Dataset`, lalu kembali ke `Overview`.

## Format Dataset

Kolom minimal:

| Kolom | Keterangan |
|---|---|
| `review_id` | ID unik review |
| `review_text` | Isi ulasan |
| `rating` | Rating 1-5 |
| `review_date` | Tanggal ulasan |
| `source` | Sumber data |
| `aspect_label` | Label aspek manual, opsional |
| `sentiment_label` | Label sentimen manual untuk training, opsional |

Nilai `sentiment_label` yang didukung: `positif`, `netral`, `negatif`.

## Google Business Profile API

Sinkronisasi Google Business Profile membutuhkan:

- `GBP_ACCOUNT_ID`
- `GBP_LOCATION_ID`
- `GBP_ACCESS_TOKEN`

Saat credential belum tersedia, dashboard tetap bisa dipakai untuk dataset manual. Setiap percobaan sync dicatat di tabel log.

## Evaluasi Model

Tab `Evaluasi Model` menjalankan:

- Baseline: TF-IDF + Multinomial Naive Bayes.
- Model usulan: TF-IDF + Chi-Square + Multinomial Naive Bayes.

Hasil yang disimpan:

- Accuracy.
- Precision macro.
- Recall macro.
- F1 macro.
- Confusion matrix.
- Top fitur Chi-Square.

## Test

```powershell
pytest
```
