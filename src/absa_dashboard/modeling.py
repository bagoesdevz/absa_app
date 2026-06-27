from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from .config import SENTIMENT_LABELS
from .database import load_reviews, save_model_evaluation
from .nlp import clean_text


@dataclass(frozen=True)
class EvaluationResult:
    model_name: str
    model_version: str
    feature_selection: str
    top_k_features: int | None
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    confusion_matrix: list[list[int]]
    training_data_size: int
    test_data_size: int
    top_features: list[str]

    def as_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "feature_selection": self.feature_selection,
            "top_k_features": self.top_k_features,
            "accuracy": self.accuracy,
            "precision_macro": self.precision_macro,
            "recall_macro": self.recall_macro,
            "f1_macro": self.f1_macro,
            "confusion_matrix": self.confusion_matrix,
            "training_data_size": self.training_data_size,
            "test_data_size": self.test_data_size,
            "top_features": self.top_features,
        }


def labeled_dataset(db_path) -> pd.DataFrame:
    reviews = load_reviews(db_path)
    if reviews.empty:
        return pd.DataFrame(columns=["text", "label"])

    df = reviews[["review_text", "manual_sentiment_label", "sentiment"]].copy()
    df["label"] = df["manual_sentiment_label"].fillna("").astype(str).str.strip()
    missing_label = df["label"].eq("") | df["label"].eq("nan")
    df.loc[missing_label, "label"] = df.loc[missing_label, "sentiment"].fillna("")
    df = df[["review_text", "label"]].drop_duplicates()
    df = df.rename(columns={"review_text": "text"})
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df = df[df["label"].isin(SENTIMENT_LABELS)]
    df["text"] = df["text"].map(lambda value: clean_text(value, remove_stopwords=True))
    df = df[df["text"].str.len() > 0]
    return df


def _split(df: pd.DataFrame):
    label_counts = df["label"].value_counts()
    stratify = df["label"] if len(label_counts) > 1 and label_counts.min() >= 2 else None
    return train_test_split(
        df["text"],
        df["label"],
        test_size=0.25,
        random_state=42,
        stratify=stratify,
    )


def _score_pipeline(
    pipeline: Pipeline,
    x_train,
    x_test,
    y_train,
    y_test,
    feature_selection: str,
    top_k_features: int | None = None,
) -> EvaluationResult:
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        labels=SENTIMENT_LABELS,
        average="macro",
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, predictions, labels=SENTIMENT_LABELS).tolist()
    top_features: list[str] = []
    if feature_selection == "chi-square":
        vectorizer = pipeline.named_steps["tfidf"]
        selector = pipeline.named_steps["chi2"]
        feature_names = vectorizer.get_feature_names_out()
        selected_scores = selector.scores_[selector.get_support()]
        selected_features = feature_names[selector.get_support()]
        ranked = sorted(
            zip(selected_features, selected_scores, strict=False),
            key=lambda item: item[1],
            reverse=True,
        )
        top_features = [name for name, _ in ranked[:30]]

    return EvaluationResult(
        model_name="TF-IDF + Multinomial Naive Bayes",
        model_version="mnb-chi2-v1" if feature_selection == "chi-square" else "mnb-baseline-v1",
        feature_selection=feature_selection,
        top_k_features=top_k_features,
        accuracy=float(accuracy_score(y_test, predictions)),
        precision_macro=float(precision),
        recall_macro=float(recall),
        f1_macro=float(f1),
        confusion_matrix=matrix,
        training_data_size=len(x_train),
        test_data_size=len(x_test),
        top_features=top_features,
    )


def run_experiments(db_path, top_k_values: list[int] | None = None) -> list[EvaluationResult]:
    df = labeled_dataset(db_path)
    if len(df) < 8 or df["label"].nunique() < 2:
        raise ValueError(
            "Dataset berlabel belum cukup untuk evaluasi. Minimal 8 review dengan setidaknya 2 kelas sentimen."
        )

    x_train, x_test, y_train, y_test = _split(df)
    baseline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, min_df=1)),
            ("nb", MultinomialNB()),
        ]
    )
    results = [
        _score_pipeline(
            baseline,
            x_train,
            x_test,
            y_train,
            y_test,
            feature_selection="none",
        )
    ]

    top_k_values = top_k_values or [100, 250, 500, 1000, 1500, 2000]
    for top_k in top_k_values:
        pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, min_df=1)),
                ("chi2", SelectKBest(score_func=chi2, k=top_k)),
                ("nb", MultinomialNB()),
            ]
        )
        try:
            results.append(
                _score_pipeline(
                    pipeline,
                    x_train,
                    x_test,
                    y_train,
                    y_test,
                    feature_selection="chi-square",
                    top_k_features=top_k,
                )
            )
        except ValueError:
            feature_count = len(TfidfVectorizer(ngram_range=(1, 2), max_features=5000, min_df=1).fit(x_train).vocabulary_)
            adjusted_k = max(1, min(top_k, feature_count))
            pipeline.set_params(chi2__k=adjusted_k)
            results.append(
                _score_pipeline(
                    pipeline,
                    x_train,
                    x_test,
                    y_train,
                    y_test,
                    feature_selection="chi-square",
                    top_k_features=adjusted_k,
                )
            )

    for result in results:
        save_model_evaluation(result.as_dict(), db_path)
    return results
