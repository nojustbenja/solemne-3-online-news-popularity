"""Rol 1: EDA y muestreo provisional reproducibles, sin transformar predictores."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (POPULARITY_THRESHOLD, PROCESSED_DATA_DIR, RAW_CSV_PATH,
                        DEV_SEED, OFFICIAL_SEED, GROUP_NUMBER, GROUP_NUMBER_CONFIRMED)
from src.data_loader import load_raw_dataset
from src.sampling import verify_sample

DEV_DIR = PROCESSED_DATA_DIR / "dev"
CHANNELS = ["data_channel_is_lifestyle", "data_channel_is_entertainment", "data_channel_is_bus", "data_channel_is_socmed", "data_channel_is_tech", "data_channel_is_world"]
DAYS = [f"weekday_is_{day}" for day in ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")]


def stratified_sample(frame: pd.DataFrame, seed: int = DEV_SEED) -> pd.DataFrame:
    """Muestra sin reemplazo; source_row_id identifica la posición original."""
    data = frame.copy()
    if "source_row_id" in data:
        raise ValueError("La entrada ya contiene source_row_id")
    if data["shares"].isna().any():
        raise ValueError("shares contiene valores faltantes")
    data["is_popular"] = data["shares"].ge(POPULARITY_THRESHOLD).astype(int)
    data.index = pd.RangeIndex(len(data), name="source_row_id")
    sample, _ = train_test_split(data, train_size=.8, random_state=seed, stratify=data["is_popular"])
    return sample.reset_index()


def _descriptions(names_path: Path) -> dict[str, str]:
    text = names_path.read_text(encoding="utf-8", errors="replace")
    block = text.split("7. Attribute Information:", 1)[1].split("8. Missing", 1)[0]
    result = {}
    for match in re.finditer(r"^\s*\d+\.\s*([A-Za-z0-9_]+):\s*(.*?)(?=^\s*\d+\.|\Z)", block, re.M | re.S):
        result[match.group(1)] = " ".join(match.group(2).split())
    return result


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_understanding(seed: int | None = None, mode: str = "DEV") -> dict:
    """Evidencia descriptiva aislada; OFFICIAL consume muestra verificada."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if mode not in {"DEV", "OFFICIAL"}:
        raise ValueError("mode debe ser DEV u OFFICIAL")
    seed = (DEV_SEED if mode == "DEV" else OFFICIAL_SEED) if seed is None else seed
    if mode == "OFFICIAL" and seed != GROUP_NUMBER:
        raise ValueError("La semilla oficial debe ser el número de grupo")
    out_dir = PROCESSED_DATA_DIR / ("dev" if mode == "DEV" else "official")
    df = load_raw_dataset()
    if not df.columns.is_unique or not all(c == c.strip() for c in df.columns):
        raise ValueError("Columnas no únicas o sin limpiar")
    descriptions = _descriptions(RAW_CSV_PATH.with_suffix(".names"))
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_path = out_dir / "sample_80.csv"
    if mode == "DEV":
        sample = stratified_sample(df, seed)
        sample.to_csv(sample_path, index=False)
    else:
        sample = verify_sample(RAW_CSV_PATH, sample_path, out_dir / "sample_manifest.json",
                               expected_mode="OFFICIAL", expected_seed=seed,
                               expected_group_number=GROUP_NUMBER,
                               group_confirmed=GROUP_NUMBER_CONFIRMED).reset_index()
    classes = df["shares"].ge(POPULARITY_THRESHOLD).astype(int)
    counts = classes.value_counts().sort_index()
    sample_counts = sample["is_popular"].value_counts().sort_index()
    comparison = pd.DataFrame({"population_n": counts, "population_pct": counts / len(df) * 100,
                               "sample_n": sample_counts, "sample_pct": sample_counts / len(sample) * 100})
    comparison["difference_percentage_points"] = comparison["sample_pct"] - comparison["population_pct"]
    comparison.index.name = "is_popular"
    comparison.to_csv(out_dir / "sample_comparison.csv")
    metadata = {"mode": mode, "seed": seed, "source_sha256": _hash(RAW_CSV_PATH),
                "sample_sha256": _hash(sample_path), "rows": len(sample), "population_rows": len(df),
                "stratify": "is_popular", "threshold": POPULARITY_THRESHOLD,
                "classes": {str(k): int(v) for k, v in sample_counts.items()},
                "without_replacement": bool(sample["source_row_id"].is_unique)}
    if mode == "DEV":
        (out_dir / "sample_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    numeric = df.select_dtypes(include="number")
    quality = pd.DataFrame({"column": df.columns, "dtype": [str(x) for x in df.dtypes],
                            "missing_count": df.isna().sum().to_numpy(),
                            "missing_pct": df.isna().mean().to_numpy() * 100})
    nonfinite = (~np.isfinite(numeric)).sum()
    quality["nonfinite_count"] = quality["column"].map(nonfinite).fillna(0).astype(int)
    quality.to_csv(out_dir / "data_quality.csv", index=False)
    records = []
    for column in df.columns:
        if column in ("shares", "url", "timedelta") or column.startswith(("kw_", "self_reference_")):
            availability = "No o no demostrada"
            risk = "Objetivo/metadato o historia posterior no verificada"
        elif column.startswith("LDA_") or "sentiment" in column or "polarity" in column or "subjectivity" in column:
            availability = "Pendiente de extractor y ajuste temporal"
            risk = "Modelo de texto y momento de ajuste por verificar"
        else:
            availability = "Posible en borrador; pendiente de confirmación editorial"
            risk = "Reproducibilidad y momento por verificar"
        records.append({"name": column, "dtype": str(df[column].dtype), "description_official": descriptions.get(column, "No disponible en .names"),
                        "missing_pct": float(df[column].isna().mean() * 100), "prepublication": availability, "leakage_risk": risk})
    dictionary = pd.DataFrame(records)
    dictionary.to_csv(out_dir / "variable_dictionary.csv", index=False)
    numeric.describe(percentiles=[.25, .5, .75]).T.to_csv(out_dir / "descriptive_statistics.csv")
    q1, q3 = numeric.quantile(.25), numeric.quantile(.75)
    iqr = q3 - q1
    outliers = ((numeric.lt(q1 - 1.5 * iqr)) | (numeric.gt(q3 + 1.5 * iqr))).sum()
    outliers.rename("outlier_count_iqr").to_csv(out_dir / "iqr_outliers.csv")
    predictors = [x for x in df.columns if x not in ("url", "timedelta", "shares")]
    rates = ["n_unique_tokens", "n_non_stop_words", "n_non_stop_unique_tokens", "global_subjectivity", "global_rate_positive_words", "global_rate_negative_words", "rate_positive_words", "rate_negative_words"]
    binary = CHANNELS + DAYS + ["is_weekend"]
    anomalies = {"rates_outside_0_1": {c: int((~df[c].between(0, 1)).sum()) for c in rates},
                 "binary_not_0_1": {c: int((~df[c].isin([0, 1])).sum()) for c in binary},
                 "negative_counts": {c: int((df[c] < 0).sum()) for c in ["shares", "n_tokens_title", "n_tokens_content", "num_hrefs", "num_self_hrefs", "num_imgs", "num_videos", "num_keywords"]}}
    channel_count = df[CHANNELS].sum(axis=1)
    day_count = df[DAYS].sum(axis=1)
    def grouped_onehot(columns: list[str]) -> pd.DataFrame:
        indicators = df[columns]
        sums = indicators.sum(axis=1)
        labels = indicators.idxmax(axis=1).str.replace("data_channel_is_", "", regex=False).str.replace("weekday_is_", "", regex=False)
        labels = labels.where(sums == 1, np.where(sums == 0, "sin_categoria", "multiples"))
        return pd.DataFrame({"group": labels, "shares": df["shares"], "popular": classes})
    channel = grouped_onehot(CHANNELS)
    day = grouped_onehot(DAYS)
    day_summary = day.groupby("group").agg(n=("popular", "size"), positive_rate=("popular", "mean"))
    day_summary.to_csv(out_dir / "day_popularity.csv")
    summary = {"mode": mode, "population_rows": len(df), "original_columns": len(df.columns),
               "declared_uci_rows": 39797, "declared_predictors": 58,
               "missing_cells": int(df.isna().sum().sum()), "nonfinite_numeric": int((~np.isfinite(numeric)).sum().sum()),
               "duplicate_full_rows": int(df.duplicated().sum()), "duplicate_urls": int(df["url"].duplicated().sum()),
               "duplicate_predictors": int(df[predictors].duplicated().sum()), "classes": {str(k): int(v) for k, v in counts.items()},
               "median_shares": float(df["shares"].median()), "mean_shares": float(df["shares"].mean()), "max_shares": int(df["shares"].max()),
               "category_none": int((channel_count == 0).sum()), "category_multiple": int((channel_count > 1).sum()),
               "day_none": int((day_count == 0).sum()), "day_multiple": int((day_count > 1).sum()), "anomalies": anomalies}
    (out_dir / "eda_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    figures = []
    def save(fig, name: str) -> None:
        fig.text(.99, .01, f"Fuente: UCI Online News Popularity; {mode}", ha="right", fontsize=8)
        fig.tight_layout(rect=[0, .035, 1, 1])
        path = out_dir / name
        fig.savefig(path, dpi=110)
        plt.close(fig)
        figures.append(str(path))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(df.shares, bins=80); axes[0].set(title="Compartidos: escala original", xlabel="Compartidos", ylabel="Artículos")
    axes[1].hist(np.log1p(df.shares), bins=60); axes[1].set(title="Distribución log1p", xlabel="log(1 + compartidos)", ylabel="Artículos")
    save(fig, "shares_distribution.png")
    fig, ax = plt.subplots(figsize=(6, 4)); bars = ax.bar(["No popular", "Popular"], [counts.get(0, 0), counts.get(1, 0)])
    for bar, value in zip(bars, [counts.get(0, 0), counts.get(1, 0)]):
        ax.text(bar.get_x() + bar.get_width()/2, value, f"{value:,} ({100*value/len(df):.1f}%)", ha="center", va="bottom")
    ax.set(title="Clases de popularidad", ylabel="Número de artículos", xlabel="Clase"); ax.set_ylim(0, max(counts)*1.15)
    save(fig, "class_distribution.png")
    fig, ax = plt.subplots(figsize=(9, 4)); grouped = list(channel.groupby("group"))
    ax.boxplot([g.shares.to_numpy() for _, g in grouped], showfliers=False)
    ax.set_xticks(range(1, len(grouped) + 1), [name for name, _ in grouped])
    ax.set_yscale("log"); ax.set(title="Compartidos por categoría (sin atípicos en gráfico)", xlabel="Categoría", ylabel="Compartidos (escala log)")
    ax.tick_params(axis="x", rotation=25); save(fig, "channel_popularity.png")
    fig, ax = plt.subplots(figsize=(9, 4)); ds = day_summary.sort_index(); ax.bar(ds.index, ds.positive_rate * 100)
    for i, (n, rate) in enumerate(zip(ds.n, ds.positive_rate)):
        ax.text(i, rate*100, f"n={n:,}", rotation=45, ha="left", fontsize=8)
    ax.set(title="Tasa de popularidad por día", xlabel="Día de publicación", ylabel="Artículos populares (%)"); ax.tick_params(axis="x", rotation=25)
    save(fig, "day_popularity.png")
    fig, ax = plt.subplots(figsize=(6, 4)); comparison[["population_pct", "sample_pct"]].plot.bar(ax=ax, rot=0)
    ax.set(title="Población y muestra estratificada", xlabel="is_popular", ylabel="Artículos (%)"); save(fig, "sample_comparison.png")
    return {"data": df, "sample": sample, "quality": quality, "dictionary": dictionary,
            "comparison": comparison, "summary": summary, "metadata": metadata,
            "day_summary": day_summary, "figures": figures, "directory": str(out_dir)}
