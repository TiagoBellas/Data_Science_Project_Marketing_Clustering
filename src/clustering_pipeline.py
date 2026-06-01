"""
Customer segmentation pipeline for the Data Mining I marketing clustering project.

The script reproduces the main deployable K-Means segmentation described in the
project report: feature engineering, missing-value treatment, standardization,
K-Means with k=5, cluster profiling, and export of clustered customers.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SPEND_COLUMNS = [
    "lifetime_spend_groceries",
    "lifetime_spend_electronics",
    "lifetime_spend_vegetables",
    "lifetime_spend_nonalcohol_drinks",
    "lifetime_spend_alcohol_drinks",
    "lifetime_spend_meat",
    "lifetime_spend_fish",
    "lifetime_spend_hygiene",
    "lifetime_spend_videogames",
    "lifetime_spend_petfood",
]

PROFILE_COLUMNS = [
    "age_first_transaction",
    "kids_home",
    "teens_home",
    "distinct_stores_visited",
    "number_complaints",
    "typical_hour",
    "lifetime_total_distinct_products",
    "promo_pct",
    "total_spend",
    "spend_per_distinct_product",
]


def extract_education_level(name: object) -> str:
    text = str(name).strip().lower()
    if text.startswith("phd") or text.startswith("ph.d"):
        return "PhD"
    if text.startswith("msc") or text.startswith("m.sc"):
        return "MSc"
    if text.startswith("bsc") or text.startswith("b.sc"):
        return "BSc"
    return "None"


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = df.copy()

    data["education_level"] = data["customer_name"].apply(extract_education_level)
    data["education_code"] = data["education_level"].map({"None": 0, "BSc": 1, "MSc": 2, "PhD": 3})
    data["gender_code"] = data["customer_gender"].str.lower().map({"male": 0, "female": 1})

    data["customer_birthdate"] = pd.to_datetime(data["customer_birthdate"], errors="coerce")
    data["birth_year"] = data["customer_birthdate"].dt.year
    data["age_first_transaction"] = data["year_first_transaction"] - data["birth_year"]

    data["promo_pct"] = data["percentage_of_products_bought_promotion"].clip(0, 1) * 100
    data["typical_hour"] = data["typical_hour"].replace(24, 0)

    data["total_spend"] = data[SPEND_COLUMNS].sum(axis=1)
    data["spend_per_distinct_product"] = data["total_spend"] / data["lifetime_total_distinct_products"].replace(0, np.nan)

    log_spend_columns = []
    for col in SPEND_COLUMNS + ["total_spend"]:
        log_col = f"log1p_{col}"
        data[log_col] = np.log1p(data[col].clip(lower=0))
        log_spend_columns.append(log_col)

    feature_columns = [
        "gender_code",
        "education_code",
        "kids_home",
        "teens_home",
        "number_complaints",
        "distinct_stores_visited",
        "typical_hour",
        "lifetime_total_distinct_products",
        "promo_pct",
        "year_first_transaction",
        "age_first_transaction",
        "latitude",
        "longitude",
        "spend_per_distinct_product",
        *log_spend_columns,
    ]

    return data[feature_columns], data


def fit_kmeans(features: pd.DataFrame, n_clusters: int = 5, random_state: int = 42) -> tuple[Pipeline, np.ndarray]:
    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state, algorithm='lloyd')),
        ]
    )
    labels = pipeline.fit_predict(features)
    return pipeline, labels


def cluster_metrics(features: pd.DataFrame, pipeline: Pipeline, labels: Iterable[int]) -> dict[str, float]:
    labels_array = np.asarray(list(labels))
    transformed = pipeline.named_steps["imputer"].transform(features)
    transformed = pipeline.named_steps["scaler"].transform(transformed)
    return {
        "silhouette": float(silhouette_score(transformed, labels_array, sample_size=min(4000, len(labels_array)), random_state=42)),
        "davies_bouldin": float(davies_bouldin_score(transformed, labels_array)),
        "calinski_harabasz": float(calinski_harabasz_score(transformed, labels_array)),
        "inertia": float(pipeline.named_steps["kmeans"].inertia_),
    }


def build_cluster_profile(data: pd.DataFrame) -> pd.DataFrame:
    profile = data.groupby("cluster", as_index=True)[PROFILE_COLUMNS].median().round(2)
    sizes = data.groupby("cluster").size().rename("n_customers")
    profile.insert(0, "n_customers", sizes)
    profile.insert(1, "pct_customers", (sizes / len(data) * 100).round(1))
    return profile.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run customer segmentation with K-Means.")
    parser.add_argument("--input", default="data/customer_info.csv", help="Path to customer_info.csv")
    parser.add_argument("--outputs", default="outputs", help="Directory for CSV outputs")
    parser.add_argument("--models", default="models", help="Directory for model artifact")
    parser.add_argument("--k", type=int, default=5, help="Number of K-Means clusters")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.outputs)
    model_dir = Path(args.models)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    features, enriched = prepare_features(df)
    pipeline, labels = fit_kmeans(features, n_clusters=args.k)
    enriched["cluster"] = labels

    profile = build_cluster_profile(enriched)
    metrics = cluster_metrics(features, pipeline, labels)

    enriched.to_csv(output_dir / "clustered_customers.csv", index=False)
    profile.to_csv(output_dir / "cluster_profile.csv", index=False)
    pd.DataFrame([metrics]).to_csv(output_dir / "model_metrics.csv", index=False)
    joblib.dump(pipeline, model_dir / "kmeans_customer_segmentation.joblib")

    print("Saved:")
    print(f"- {output_dir / 'clustered_customers.csv'}")
    print(f"- {output_dir / 'cluster_profile.csv'}")
    print(f"- {output_dir / 'model_metrics.csv'}")
    print(f"- {model_dir / 'kmeans_customer_segmentation.joblib'}")
    print("\nMetrics:")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
