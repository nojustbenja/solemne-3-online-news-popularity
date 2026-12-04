"""Genera el CSV reducido que alimenta la pestaña 1 del dashboard.

La muestra oficial (`data/processed/official/sample_80.csv`, ~17 MB) está en
`.gitignore` y no viaja a Streamlit Community Cloud. La pestaña 1 solo usa dos
columnas (`shares` e `is_weekend`), así que este script las extrae a
`data/processed/official/dashboard_shares.csv`, que sí se versiona: la app lee
ese archivo igual en local y en la nube.

Antes de derivar nada verifica el SHA-256 de la muestra contra
`data/processed/official/sample_manifest.json`: si no coincide, la muestra no
es la oficial (semilla 20) y el CSV no se escribe.

Uso, desde la raíz del repositorio:
    python scripts/make_dashboard_data.py

Para regenerar la muestra primero:
    python scripts/make_official_sample.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src.config import (  # noqa: E402
    DASHBOARD_SHARES_PATH,
    POPULARITY_THRESHOLD,
    SAMPLE_80_PATH,
)

MANIFEST_PATH = SAMPLE_80_PATH.parent / "sample_manifest.json"
COLUMNS = ["shares", "is_weekend"]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_dashboard_shares(
    sample_path: Path = SAMPLE_80_PATH,
    manifest_path: Path = MANIFEST_PATH,
    output_path: Path = DASHBOARD_SHARES_PATH,
) -> pd.DataFrame:
    """Deriva `shares` e `is_weekend` de la muestra oficial y escribe el CSV versionado."""
    if not sample_path.is_file():
        raise FileNotFoundError(
            f"Falta {sample_path}. Regenerarla con: python scripts/make_official_sample.py"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    esperado = manifest["sample_sha256"]
    obtenido = _sha256(sample_path)
    if obtenido != esperado:
        raise ValueError(
            f"El SHA-256 de {sample_path.name} no coincide con el manifiesto: "
            f"esperado {esperado}, obtenido {obtenido}. "
            "Regenerar la muestra con: python scripts/make_official_sample.py"
        )

    df = pd.read_csv(sample_path, usecols=COLUMNS)
    if len(df) != manifest["sample_size"]:
        raise ValueError(
            f"{sample_path.name} tiene {len(df)} filas y el manifiesto declara "
            f"{manifest['sample_size']}"
        )
    if df[COLUMNS].isna().any().any():
        raise ValueError(f"{sample_path.name} trae valores nulos en {COLUMNS}")

    df = df.astype({"shares": "int64", "is_weekend": "int8"})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def _resumen(df: pd.DataFrame) -> dict[str, float]:
    fin_de_semana = df[df["is_weekend"] == 1]["shares"]
    dia_habil = df[df["is_weekend"] == 0]["shares"]
    return {
        "articulos": int(len(df)),
        "pct_populares_fin_de_semana": float(
            (fin_de_semana >= POPULARITY_THRESHOLD).mean() * 100
        ),
        "pct_populares_dia_habil": float((dia_habil >= POPULARITY_THRESHOLD).mean() * 100),
        "mediana_fin_de_semana": float(fin_de_semana.median()),
        "mediana_dia_habil": float(dia_habil.median()),
    }


def main() -> None:
    df = build_dashboard_shares()
    resumen = _resumen(df)
    print(f"Escrito {DASHBOARD_SHARES_PATH} ({len(df)} filas, {len(df.columns)} columnas)")
    print(
        "Hallazgo: fin de semana "
        f"{resumen['pct_populares_fin_de_semana']:.1f} % populares "
        f"(mediana {resumen['mediana_fin_de_semana']:,.0f}) vs día hábil "
        f"{resumen['pct_populares_dia_habil']:.1f} % "
        f"(mediana {resumen['mediana_dia_habil']:,.0f}); "
        f"{resumen['articulos']:,} artículos."
    )


if __name__ == "__main__":
    main()
