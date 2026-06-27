from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from absa_dashboard.config import ASPECT_KEYWORDS, DEFAULT_DB_PATH, SENTIMENT_LABELS, load_settings
from absa_dashboard.database import (
    analyze_pending_reviews,
    connect,
    import_reviews_frame,
    init_db,
    load_model_evaluations,
    load_reviews,
    load_sync_logs,
    normalize_import_frame,
)
from absa_dashboard.google_business import GoogleBusinessProfileClient, sync_google_reviews
from absa_dashboard.modeling import run_experiments
from absa_dashboard.ui import (
    COLORS,
    aspect_card,
    inject_theme,
    metric_card,
    metric_grid,
    page_header,
    priority_item,
    style_plotly,
)


DB_PATH = Path(os.getenv("ABSA_DB_PATH", str(DEFAULT_DB_PATH)))
SENTIMENT_COLORS = {
    "positif": COLORS["positive"],
    "netral": COLORS["neutral"],
    "negatif": COLORS["negative"],
}


st.set_page_config(
    page_title="HealthAI Monitor",
    page_icon="H",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_theme()


def authenticate(username: str, password: str) -> dict | None:
    init_db(DB_PATH)
    with connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT username, role FROM app_users WHERE username = ? AND password = ?",
            (username, password),
        ).fetchone()
    return dict(row) if row else None


def login_screen() -> None:
    st.markdown(
        """
        <div class="login-brand">
          <div class="brand-name">Health<span>AI</span></div>
          <div class="login-tagline">Hospital service intelligence powered by aspect-based sentiment analysis</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _, center, _ = st.columns([1, 1.15, 1])
    with center:
        with st.container(border=True):
            st.subheader("Masuk ke Command Center")
            st.caption("RSUD dr. R. Soedarsono Kota Pasuruan")
            with st.form("login_form"):
                username = st.text_input("Username", value="admin")
                password = st.text_input("Password", type="password", value="admin123")
                submitted = st.form_submit_button("Masuk", use_container_width=True)
            if submitted:
                user = authenticate(username, password)
                if user:
                    st.session_state["user"] = user
                    st.rerun()
                st.error("Username atau password tidak sesuai.")


@st.cache_data(show_spinner=False)
def cached_reviews() -> pd.DataFrame:
    return load_reviews(DB_PATH)


@st.cache_data(show_spinner=False)
def cached_logs() -> pd.DataFrame:
    return load_sync_logs(DB_PATH)


@st.cache_data(show_spinner=False)
def cached_evaluations() -> pd.DataFrame:
    return load_model_evaluations(DB_PATH)


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["review_date"] = pd.to_datetime(out["create_time"], errors="coerce")
    out["review_month"] = out["review_date"].dt.to_period("M").astype(str)
    return out


def filter_controls(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    min_date = pd.to_datetime(df["review_date"], errors="coerce").min()
    max_date = pd.to_datetime(df["review_date"], errors="coerce").max()
    with st.expander("Filter data", expanded=False):
        if pd.notna(min_date) and pd.notna(max_date):
            date_range = st.date_input(
                "Periode review",
                value=(min_date.date(), max_date.date()),
                min_value=min_date.date(),
                max_value=max_date.date(),
            )
        else:
            date_range = ()
        aspects = sorted(df["aspect"].dropna().unique())
        selected_aspects = st.multiselect("Aspek", aspects, default=aspects)
        selected_sentiments = st.multiselect("Sentimen", SENTIMENT_LABELS, default=SENTIMENT_LABELS)
        ratings = sorted(int(rating) for rating in df["rating"].dropna().unique())
        selected_ratings = st.multiselect("Rating", ratings, default=ratings)

    filtered = df.copy()
    if len(date_range) == 2:
        start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        filtered = filtered[
            filtered["review_date"].isna()
            | ((filtered["review_date"] >= start) & (filtered["review_date"] < end + pd.Timedelta(days=1)))
        ]
    if selected_aspects:
        filtered = filtered[filtered["aspect"].isin(selected_aspects)]
    if selected_sentiments:
        filtered = filtered[filtered["sentiment"].isin(selected_sentiments)]
    if selected_ratings:
        filtered = filtered[filtered["rating"].isin(selected_ratings)]
    return filtered


def sidebar_navigation(user: dict, raw_df: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-lockup">
              <div class="brand-name">Health<span>AI</span></div>
              <div class="brand-subtitle">Service Quality Monitor</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="user-panel">
              <strong>{user['username'].title()}</strong>
              <span>{user['role']} · RSUD Soedarsono</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigasi",
            ["Dashboard", "Analisis Aspek", "Detail Review", "Evaluasi Model", "Import Data", "Sinkronisasi"],
            label_visibility="collapsed",
        )
        filtered = filter_controls(raw_df) if page in {"Dashboard", "Analisis Aspek", "Detail Review"} else raw_df
        st.divider()
        if st.button("Refresh Data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        if st.button("Keluar", use_container_width=True):
            st.session_state.pop("user", None)
            st.rerun()
    return page, filtered


def sentiment_counts(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["sentiment"].value_counts().reindex(SENTIMENT_LABELS, fill_value=0).reset_index()
    counts.columns = ["sentiment", "count"]
    return counts


def priority_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["aspect", "total", "negative_count", "negative_ratio", "priority_score", "status"])
    aspect_total = df.groupby("aspect").size().rename("total")
    negative = df[df["sentiment"] == "negatif"].groupby("aspect").size().rename("negative_count")
    table = pd.concat([aspect_total, negative], axis=1).fillna(0)
    table["negative_count"] = table["negative_count"].astype(int)
    table["negative_ratio"] = (table["negative_count"] / table["total"]).fillna(0)
    max_negative = max(table["negative_count"].max(), 1)
    table["priority_score"] = (
        (table["negative_count"] / max_negative * 50) + (table["negative_ratio"] * 30)
    ).round(1)
    table["status"] = pd.cut(
        table["priority_score"],
        bins=[-1, 30, 60, 80, 101],
        labels=["Rendah", "Sedang", "Tinggi", "Sangat Tinggi"],
    ).astype(str)
    return table.reset_index().sort_values("priority_score", ascending=False)


def priority_accent(score: float) -> str:
    if score > 80:
        return COLORS["magenta"]
    if score > 60:
        return COLORS["negative"]
    if score > 30:
        return COLORS["warning"]
    return COLORS["positive"]


def make_excel_export(df: pd.DataFrame, priority: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="review_detail", index=False)
        sentiment_counts(df).to_excel(writer, sheet_name="sentiment_summary", index=False)
        priority.to_excel(writer, sheet_name="priority_aspect", index=False)
    return buffer.getvalue()


def flash_and_rerun(message: str, level: str = "success") -> None:
    st.session_state["flash"] = {"message": message, "level": level}
    st.cache_data.clear()
    st.rerun()


def section_heading(title: str, caption: str = "") -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if caption:
        st.markdown(f'<div class="section-caption">{caption}</div>', unsafe_allow_html=True)


def overview_page(df: pd.DataFrame) -> None:
    st.markdown('<div class="dashboard-heading">Dashboard Utama</div>', unsafe_allow_html=True)
    review_level = df.drop_duplicates("id") if not df.empty else df
    counts = sentiment_counts(df)
    priority = priority_table(df)
    total_reviews = len(review_level)
    avg_rating = review_level["rating"].dropna().mean() if total_reviews else 0
    sentiment_total = max(int(counts["count"].sum()), 1)
    positive_pct = counts.loc[counts["sentiment"] == "positif", "count"].sum() / sentiment_total * 100
    negative_pct = counts.loc[counts["sentiment"] == "negatif", "count"].sum() / sentiment_total * 100

    cards = [
        metric_card("Total Review", f"{total_reviews:,}", "Review unik pada periode aktif", "#FFFFFF", "linear-gradient(145deg,#7040F4,#A24CDC)"),
        metric_card("Average Rating", f"{avg_rating:.1f} / 5", "Rata-rata rating Google Maps", "#FFFFFF", "linear-gradient(145deg,#179FDC,#25D7D0)"),
        metric_card("Positive Sentiment", f"{positive_pct:.0f}%", "Proporsi mention aspek positif", "#FFFFFF", "linear-gradient(145deg,#FFC4A4,#FF6288)"),
        metric_card("Negative Sentiment", f"{negative_pct:.0f}%", "Proporsi mention yang perlu perhatian", "#FFFFFF", "linear-gradient(145deg,#D36DDA,#6968FA)"),
    ]
    st.markdown(metric_grid(cards), unsafe_allow_html=True)

    st.markdown('<div class="row-spacer"></div>', unsafe_allow_html=True)
    chart_left, chart_right = st.columns([0.33, 0.67], gap="medium")
    with chart_left:
        with st.container(border=True, height=320):
            section_heading("Distribusi Sentimen", "Komposisi sentimen seluruh aspek")
            fig = px.pie(
                counts,
                names="sentiment",
                values="count",
                color="sentiment",
                color_discrete_map=SENTIMENT_COLORS,
                hole=0.66,
            )
            fig.update_traces(textinfo="percent", textfont_size=12, marker=dict(line=dict(color="#121222", width=3)))
            style_plotly(fig, 245).update_layout(showlegend=True)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with chart_right:
        with st.container(border=True, height=320):
            section_heading("Tren Sentimen", "Perubahan volume sentimen dari waktu ke waktu")
            if not df.empty:
                trend = df.groupby(["review_month", "sentiment"]).size().reset_index(name="count")
                fig = px.line(
                    trend,
                    x="review_month",
                    y="count",
                    color="sentiment",
                    markers=True,
                    color_discrete_map=SENTIMENT_COLORS,
                )
                fig.update_traces(line=dict(width=3), marker=dict(size=7))
                style_plotly(fig, 245).update_layout(xaxis_title="", yaxis_title="Jumlah mention")
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            else:
                st.info("Belum ada data tren.")

    st.markdown('<div class="row-spacer"></div>', unsafe_allow_html=True)
    lower_left, lower_right = st.columns([0.67, 0.33], gap="medium")
    with lower_left:
        with st.container(border=True, height=320):
            section_heading("Ranking Aspek Negatif", "Fokus perbaikan berdasarkan priority score")
            if priority.empty:
                st.info("Belum ada data prioritas.")
            else:
                for row in priority.head(3).itertuples():
                    st.markdown(
                        priority_item(row.aspect, row.priority_score, f"{row.status} · {row.negative_count} keluhan", priority_accent(row.priority_score)),
                        unsafe_allow_html=True,
                    )
    with lower_right:
        with st.container(border=True, height=320):
            section_heading("Ulasan Negatif Terbaru", "Masukan publik yang membutuhkan tindak lanjut")
            negative_reviews = df[df["sentiment"] == "negatif"].drop_duplicates("id").head(4)
            if negative_reviews.empty:
                st.info("Tidak ada ulasan negatif pada filter aktif.")
            else:
                st.dataframe(
                    negative_reviews[["review_date", "aspect", "rating", "review_text"]],
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "review_date": st.column_config.DatetimeColumn("Tanggal", format="DD MMM YYYY"),
                        "aspect": "Aspek",
                        "rating": st.column_config.NumberColumn("Rating", format="%d / 5"),
                        "review_text": st.column_config.TextColumn("Feedback", width="large"),
                    },
                )

    st.download_button(
        "Export laporan Excel",
        data=make_excel_export(df, priority),
        file_name="healthai_service_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )


def aspect_page(df: pd.DataFrame) -> None:
    page_header(
        "Analisis Aspek",
        "Perbandingan kesehatan sentimen dan urgensi perbaikan setiap area layanan",
        "Service Intelligence",
    )
    if df.empty:
        st.info("Belum ada data aspek pada filter aktif.")
        return

    pivot = df.groupby(["aspect", "sentiment"]).size().unstack(fill_value=0)
    for label in SENTIMENT_LABELS:
        if label not in pivot:
            pivot[label] = 0
    pivot["total"] = pivot[SENTIMENT_LABELS].sum(axis=1)
    priority = priority_table(df).set_index("aspect")
    pivot = pivot.join(priority[["priority_score", "status"]], how="left").fillna({"priority_score": 0, "status": "Rendah"})
    pivot = pivot.sort_values("priority_score", ascending=False)

    columns = st.columns(3, gap="medium")
    for index, (aspect, row) in enumerate(pivot.iterrows()):
        total = max(float(row["total"]), 1)
        score = float(row["priority_score"])
        columns[index % 3].markdown(
            aspect_card(
                aspect,
                score,
                str(row["status"]),
                float(row["positif"]) / total * 100,
                float(row["netral"]) / total * 100,
                float(row["negatif"]) / total * 100,
                priority_accent(score),
            ),
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        section_heading("Perbandingan Volume Sentimen", "Jumlah positif, netral, dan negatif per aspek")
        aspect_sentiment = df.groupby(["aspect", "sentiment"]).size().reset_index(name="count")
        fig = px.bar(
            aspect_sentiment,
            x="aspect",
            y="count",
            color="sentiment",
            barmode="group",
            color_discrete_map=SENTIMENT_COLORS,
        )
        style_plotly(fig, 400).update_layout(xaxis_title="", yaxis_title="Jumlah mention")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with st.expander("Lihat keyword mapping aspek"):
        keyword_rows = [{"Aspek": aspect, "Keywords": ", ".join(keywords)} for aspect, keywords in ASPECT_KEYWORDS.items()]
        st.dataframe(pd.DataFrame(keyword_rows), use_container_width=True, hide_index=True)


def reviews_page(df: pd.DataFrame) -> None:
    page_header(
        "Detail Review",
        "Telusuri feedback publik berdasarkan aspek, sentimen, rating, dan periode",
        "Patient Feedback",
    )
    if df.empty:
        st.info("Belum ada review pada filter aktif.")
        return

    review_level = df.drop_duplicates("id")
    negative = int((df["sentiment"] == "negatif").sum())
    avg_confidence = df["confidence_score"].dropna().mean()
    st.markdown(
        metric_grid(
            [
                metric_card("Review Tersaring", f"{len(review_level):,}", "Review unik", COLORS["secondary"]),
                metric_card("Mention Negatif", f"{negative:,}", "Perlu tindak lanjut", COLORS["negative"]),
                metric_card("Average Confidence", f"{avg_confidence * 100:.0f}%", "Keyakinan klasifikasi", COLORS["positive"]),
            ],
            compact=True,
        ),
        unsafe_allow_html=True,
    )

    query = st.text_input("Cari teks review", placeholder="Cari keluhan, pujian, atau kata kunci layanan...")
    view = df[df["review_text"].str.contains(query, case=False, na=False)] if query else df.copy()
    columns_to_show = ["review_date", "rating", "aspect", "sentiment", "confidence_score", "review_text", "source"]
    with st.container(border=True):
        section_heading("Review Explorer", f"Menampilkan {len(view):,} hasil analisis aspek")
        st.dataframe(
            view[columns_to_show],
            use_container_width=True,
            hide_index=True,
            column_config={
                "review_date": st.column_config.DatetimeColumn("Tanggal", format="DD MMM YYYY"),
                "rating": st.column_config.NumberColumn("Rating", format="%d / 5"),
                "aspect": "Aspek",
                "sentiment": "Sentimen",
                "confidence_score": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.0%%"),
                "review_text": st.column_config.TextColumn("Feedback", width="large"),
                "source": "Sumber",
            },
        )
    st.download_button(
        "Export detail CSV",
        data=view[columns_to_show].to_csv(index=False).encode("utf-8"),
        file_name="healthai_review_detail.csv",
        mime="text/csv",
        use_container_width=True,
    )


def model_page() -> None:
    page_header(
        "Evaluasi Model",
        "Bandingkan baseline Naive Bayes dengan seleksi fitur Chi-Square",
        "Research Lab",
    )
    st.caption("Evaluasi memakai label manual jika tersedia; jika belum, hasil analisis awal dipakai sebagai seed label agar eksperimen tetap bisa dijalankan.")
    if st.button("Jalankan eksperimen baseline dan Chi-Square", use_container_width=True):
        try:
            with st.spinner("Melatih dan mengevaluasi model..."):
                results = run_experiments(DB_PATH)
            flash_and_rerun(f"{len(results)} eksperimen selesai dan tersimpan.")
        except Exception as exc:
            st.error(str(exc))

    evaluations = cached_evaluations()
    if evaluations.empty:
        st.info("Belum ada evaluasi model. Jalankan eksperimen untuk membuat baseline pertama.")
        return

    latest = evaluations.iloc[0]
    st.markdown(
        metric_grid(
            [
                metric_card(label, f"{float(latest[field]) * 100:.1f}%", str(latest["model_version"]), accent)
                for label, field, accent in [
                    ("Accuracy", "accuracy", COLORS["primary"]),
                    ("Precision Macro", "precision_macro", COLORS["secondary"]),
                    ("Recall Macro", "recall_macro", COLORS["warning"]),
                    ("F1 Macro", "f1_macro", COLORS["positive"]),
                ]
            ]
        ),
        unsafe_allow_html=True,
    )

    left, right = st.columns([0.58, 0.42])
    with left:
        with st.container(border=True):
            section_heading("Riwayat Eksperimen", "Baseline dan seluruh konfigurasi top-k")
            display_cols = [
                "model_version", "feature_selection", "top_k_features", "accuracy",
                "precision_macro", "recall_macro", "f1_macro", "evaluated_at",
            ]
            st.dataframe(evaluations[display_cols], use_container_width=True, hide_index=True)
    with right:
        with st.container(border=True):
            section_heading("Confusion Matrix", str(latest["model_version"]))
            matrix = pd.DataFrame(json.loads(latest["confusion_matrix"]), index=SENTIMENT_LABELS, columns=SENTIMENT_LABELS)
            fig = px.imshow(matrix, text_auto=True, color_continuous_scale=[[0, "#17172F"], [1, "#8A3FFC"]])
            style_plotly(fig, 360).update_layout(xaxis_title="Prediksi", yaxis_title="Aktual", coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    top_features = json.loads(latest["top_features"] or "[]")
    if top_features:
        with st.expander("Top fitur Chi-Square"):
            st.write(", ".join(top_features))


def import_page() -> None:
    page_header(
        "Import Dataset",
        "Masukkan historical review CSV/XLSX untuk analisis dan pelatihan model",
        "Data Operations",
    )
    left, right = st.columns([0.62, 0.38])
    with left:
        with st.container(border=True):
            section_heading("Upload Dataset", "Format yang didukung: CSV dan Excel")
            uploaded = st.file_uploader("Pilih file dataset", type=["csv", "xlsx"])
            if uploaded:
                frame = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_excel(uploaded)
                st.dataframe(frame.head(20), use_container_width=True, hide_index=True)
                try:
                    _, detected_columns = normalize_import_frame(frame)
                    mapping_text = ", ".join(
                        f"{source} → {target}" for target, source in detected_columns.items()
                    )
                    st.success(f"Kolom terdeteksi: {mapping_text}")
                    import_ready = True
                except ValueError as exc:
                    st.error(str(exc))
                    import_ready = False

                if st.button("Import dan analisis", use_container_width=True, disabled=not import_ready):
                    try:
                        result = import_reviews_frame(frame, DB_PATH)
                        flash_and_rerun(
                            "Import selesai: "
                            f"{result['inserted']} baru, {result['updated']} diperbarui, "
                            f"{result['skipped']} tidak berubah dari {result['seen']} baris valid."
                        )
                    except ValueError as exc:
                        st.error(str(exc))
    with right:
        with st.container(border=True):
            section_heading("Quick Actions", "Gunakan dataset demo atau proses ulang antrean")
            sample_path = Path("sample_data/reviews_sample.csv")
            if sample_path.exists() and st.button("Muat sample dataset", use_container_width=True):
                result = import_reviews_frame(pd.read_csv(sample_path), DB_PATH)
                flash_and_rerun(
                    f"Sample dataset: {result['inserted']} baru, {result['updated']} diperbarui, "
                    f"{result['skipped']} tidak berubah."
                )
            if st.button("Analisis ulang review pending", use_container_width=True):
                processed = analyze_pending_reviews(DB_PATH)
                flash_and_rerun(f"{processed} review diproses.")
            st.caption("Kolom label manual bersifat opsional, tetapi dibutuhkan untuk evaluasi model penelitian.")


def sync_page() -> None:
    page_header(
        "Sinkronisasi Data",
        "Kelola koneksi dan riwayat pengambilan review Google Business Profile",
        "Integration Hub",
    )
    settings = load_settings()
    client = GoogleBusinessProfileClient(settings)
    configured = [
        ("Account ID", bool(settings.google_account_id)),
        ("Location ID", bool(settings.google_location_id)),
        ("Access Token", bool(settings.google_access_token)),
    ]
    st.markdown(
        metric_grid(
            [
                metric_card(
                    label,
                    "Ready" if ready else "Missing",
                    "Google Business Profile credential",
                    COLORS["positive"] if ready else COLORS["warning"],
                )
                for label, ready in configured
            ],
            compact=True,
        ),
        unsafe_allow_html=True,
    )

    if st.button("Jalankan sync Google Reviews", use_container_width=True, disabled=not client.is_configured):
        with st.spinner("Mengambil review dari Google Business Profile API..."):
            result = sync_google_reviews(DB_PATH, client)
        if result.status == "success":
            flash_and_rerun(
                f"Sync selesai. Seen: {result.records_seen}, inserted: {result.records_inserted}, updated: {result.records_updated}."
            )
        else:
            st.error(result.message)
    if not client.is_configured:
        st.warning("Lengkapi GBP_ACCOUNT_ID, GBP_LOCATION_ID, dan GBP_ACCESS_TOKEN sebelum menjalankan sinkronisasi.")

    with st.container(border=True):
        section_heading("Log Sinkronisasi", "100 aktivitas terbaru")
        st.dataframe(cached_logs(), use_container_width=True, hide_index=True)


def main() -> None:
    init_db(DB_PATH)
    if "user" not in st.session_state:
        login_screen()
        return

    raw_df = normalize_dates(cached_reviews())
    page, df = sidebar_navigation(st.session_state["user"], raw_df)

    flash = st.session_state.pop("flash", None)
    if flash:
        getattr(st, flash["level"])(flash["message"])

    pages = {
        "Dashboard": lambda: overview_page(df),
        "Analisis Aspek": lambda: aspect_page(df),
        "Detail Review": lambda: reviews_page(df),
        "Evaluasi Model": model_page,
        "Import Data": import_page,
        "Sinkronisasi": sync_page,
    }
    pages[page]()


if __name__ == "__main__":
    main()
