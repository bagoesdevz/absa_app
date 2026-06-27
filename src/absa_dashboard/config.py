from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "absa_healthcare.db"


ASPECT_KEYWORDS: dict[str, list[str]] = {
    "Pendaftaran & Administrasi": [
        "daftar",
        "pendaftaran",
        "loket",
        "antre",
        "antri",
        "administrasi",
        "bpjs",
        "rujukan",
        "nomor antrian",
    ],
    "Birokrasi & Prosedur": [
        "birokrasi",
        "prosedur",
        "berbelit",
        "surat",
        "alur",
        "syarat",
        "lambat",
        "ribet",
    ],
    "Dokter": [
        "dokter",
        "spesialis",
        "diagnosa",
        "diagnosis",
        "periksa",
        "resep",
        "konsultasi",
        "visite",
    ],
    "Perawat": [
        "perawat",
        "suster",
        "rawat",
        "infus",
        "suntik",
        "jaga",
        "respons",
        "respon",
    ],
    "Fasilitas & Ruangan": [
        "kamar",
        "ruangan",
        "ranjang",
        "ac",
        "kursi",
        "parkir",
        "musholla",
        "mushola",
        "toilet",
        "ruang tunggu",
    ],
    "Kebersihan": [
        "bersih",
        "kotor",
        "bau",
        "sampah",
        "toilet",
        "lantai",
        "nyamuk",
        "lalat",
        "jorok",
    ],
    "Obat & Farmasi": [
        "obat",
        "farmasi",
        "apotek",
        "resep",
        "stok",
        "tebus obat",
        "antre obat",
        "antri obat",
    ],
    "Biaya & Pembayaran": [
        "biaya",
        "bayar",
        "kasir",
        "mahal",
        "murah",
        "gratis",
        "bpjs",
        "umum",
        "pembayaran",
    ],
}


SENTIMENT_LABELS = ["positif", "netral", "negatif"]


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
    "tidak ramah",
    "menunggu",
    "antri",
    "antre",
}


SLANG_MAP = {
    "gk": "tidak",
    "ga": "tidak",
    "gak": "tidak",
    "nggak": "tidak",
    "tdk": "tidak",
    "bgt": "banget",
    "dok": "dokter",
    "suster": "perawat",
    "antri": "antre",
    "rs": "rumah sakit",
    "yg": "yang",
    "dgn": "dengan",
}


STOPWORDS_ID = {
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
}


@dataclass(frozen=True)
class Settings:
    db_path: Path = DEFAULT_DB_PATH
    google_account_id: str | None = None
    google_location_id: str | None = None
    google_access_token: str | None = None
    sync_frequency_hours: int = 24


def load_settings() -> Settings:
    return Settings(
        db_path=Path(os.getenv("ABSA_DB_PATH", DEFAULT_DB_PATH)),
        google_account_id=os.getenv("GBP_ACCOUNT_ID"),
        google_location_id=os.getenv("GBP_LOCATION_ID"),
        google_access_token=os.getenv("GBP_ACCESS_TOKEN"),
        sync_frequency_hours=int(os.getenv("SYNC_FREQUENCY_HOURS", "24")),
    )

