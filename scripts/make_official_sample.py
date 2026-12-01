"""Genera y verifica la muestra oficial (80 %, estratificada, semilla = grupo 20).

Uso, desde la raíz del repositorio y con el CSV en data/raw/:
    python scripts/make_official_sample.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import GROUP_NUMBER, PROCESSED_DATA_DIR, RAW_CSV_PATH  # noqa: E402
from src.sampling import generate_sample, verify_sample  # noqa: E402

if not RAW_CSV_PATH.is_file():
    sys.exit(f"Falta {RAW_CSV_PATH}. Ejecuta primero: python -m src.data_loader")

out = PROCESSED_DATA_DIR / "official"
sample, manifest = out / "sample_80.csv", out / "sample_manifest.json"
generate_sample(RAW_CSV_PATH, sample, manifest, mode="OFFICIAL", seed=GROUP_NUMBER,
                group_number=GROUP_NUMBER, group_confirmed=True)
df = verify_sample(RAW_CSV_PATH, sample, manifest, expected_mode="OFFICIAL",
                   expected_seed=GROUP_NUMBER, expected_group_number=GROUP_NUMBER,
                   group_confirmed=True)
print(f"Muestra oficial verificada: {len(df)} filas -> {sample}")
