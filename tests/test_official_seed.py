"""La semilla oficial del grupo (20) gobierra todo el camino OFFICIAL.

Tarea E: el modelo oficial debe ejecutarse con la semilla fija 20
(GROUP_NUMBER), nunca con una aleatoria ni con DEV_SEED = 7319, que solo
reproduce el historial DEV. Cada test declara qué fuente garantiza y falla
si alguna semilla efectiva deja de ser 20 en el camino OFFICIAL.
"""
from __future__ import annotations

import hashlib
import json
import re

import joblib
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer

from src import config
from src.modeling import validate_mode
from src.modeling_traceability import create_partition_plan
from src.sampling import _make

OFFICIAL_DIR = config.PROCESSED_DATA_DIR / "official"
SAMPLE_80 = OFFICIAL_DIR / "sample_80.csv"
MANIFEST = OFFICIAL_DIR / "sample_manifest.json"
RUNS_DIR = config.MODELS_DIR / "official" / "runs"
CRITERION_PATH = config.DOCS_DIR / "CRITERIO_EXITO.json"

sin_muestra = pytest.mark.skipif(
    not (SAMPLE_80.is_file() and MANIFEST.is_file()),
    reason="Falta data/processed/official/sample_80.csv o sample_manifest.json; regenerar con scripts/make_official_sample.py",
)
sin_csv_crudo = pytest.mark.skipif(
    not config.RAW_CSV_PATH.is_file(),
    reason="Falta data/raw/OnlineNewsPopularity.csv; ejecutar python -m src.data_loader",
)


def _runs_oficiales() -> list:
    return sorted(p for p in RUNS_DIR.glob("official-*") if (p / "metadata.json").is_file())


def _manifiesto() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _cargar_muestra() -> pd.DataFrame:
    sample = pd.read_csv(SAMPLE_80).set_index("source_row_id")
    sample.columns = sample.columns.str.strip()
    return sample


def test_las_constantes_de_semilla_separan_oficial_y_dev():
    assert config.OFFICIAL_SEED == config.GROUP_NUMBER == 20
    assert config.DEV_SEED == 7319
    assert config.DEV_SEED != config.OFFICIAL_SEED


def test_validate_mode_dev_devuelve_7319_y_solo_para_dev():
    assert validate_mode("DEV") == config.DEV_SEED == 7319


def test_validate_mode_rechaza_dev_seed_como_grupo_oficial():
    with pytest.raises(ValueError, match="OFFICIAL requiere"):
        validate_mode("OFFICIAL", group_number=config.DEV_SEED)


@sin_muestra
@sin_csv_crudo
def test_validate_mode_official_devuelve_20_y_nunca_7319():
    seed = validate_mode(
        "OFFICIAL",
        group_number=config.GROUP_NUMBER,
        official_sample=SAMPLE_80,
        sample_manifest=MANIFEST,
        criterion_path=CRITERION_PATH,
        preprocessor=SimpleImputer(strategy="median"),
    )
    assert seed == 20
    assert seed != config.DEV_SEED


def test_pipeline_publicado_tiene_todos_los_random_state_en_20():
    pipeline = joblib.load(config.FINAL_PIPELINE_PATH)
    parametros = pipeline.get_params(deep=True)
    random_states = {nombre: valor for nombre, valor in parametros.items()
                     if nombre == "random_state" or nombre.endswith("__random_state")}
    assert random_states, "El pipeline publicado no expone ningún parámetro random_state"
    assert None not in random_states.values(), f"random_state sin fijar: {random_states}"
    assert set(random_states.values()) == {config.OFFICIAL_SEED}, (
        f"Semillas efectivas del pipeline: {random_states}"
    )
    assert config.DEV_SEED not in random_states.values()
    assert pipeline.named_steps["model"].random_state == config.OFFICIAL_SEED


def test_los_manifiestos_del_run_oficial_registran_semilla_20():
    runs = _runs_oficiales()
    assert runs, "No hay ejecuciones oficiales en models/official/runs"
    for run in runs:
        metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
        particion = json.loads((run / "partition_metadata.json").read_text(encoding="utf-8"))
        assert metadata["mode"] == "OFFICIAL"
        assert metadata["seed"] == config.OFFICIAL_SEED == 20
        assert metadata["seed"] != config.DEV_SEED
        assert metadata["selected_parameters"]["random_state"] == config.OFFICIAL_SEED
        assert particion["seed"] == config.OFFICIAL_SEED == 20
        manifest = _manifiesto()
        assert manifest["mode"] == "OFFICIAL"
        assert manifest["seed"] == manifest["official_group_number"] == config.OFFICIAL_SEED == 20
        assert manifest["sample_sha256"] == metadata["sample_sha256"] == particion["sample_sha256"]


@sin_muestra
def test_particion_con_semilla_20_reproduce_train_row_ids_y_7319_no():
    manifest = _manifiesto()
    runs = [run for run in _runs_oficiales()
            if json.loads((run / "partition_metadata.json").read_text(encoding="utf-8"))
            .get("sample_sha256") == manifest["sample_sha256"]]
    assert runs, "Ninguna ejecución oficial corresponde al manifiesto de la muestra"
    esperados = pd.read_csv(runs[-1] / "train_row_ids.csv")["source_row_id"].tolist()
    muestra = _cargar_muestra()
    hash_muestra = hashlib.sha256(SAMPLE_80.read_bytes()).hexdigest()
    plan_20 = create_partition_plan(muestra, config.OFFICIAL_SEED, hash_muestra)
    assert plan_20["train_ids"] == esperados
    plan_dev = create_partition_plan(muestra, config.DEV_SEED, hash_muestra)
    assert plan_dev["train_ids"] != esperados


@sin_muestra
@sin_csv_crudo
def test_muestra_80_con_semilla_20_reproduce_el_sha256_del_manifiesto():
    manifest = _manifiesto()
    _, muestra_20, _ = _make(config.RAW_CSV_PATH.read_bytes(), "OFFICIAL",
                             config.OFFICIAL_SEED, config.GROUP_NUMBER)
    assert hashlib.sha256(muestra_20).hexdigest() == manifest["sample_sha256"]


@sin_muestra
@sin_csv_crudo
def test_muestra_80_no_se_reproduce_con_la_semilla_dev_7319():
    manifest = _manifiesto()
    _, muestra_dev, _ = _make(config.RAW_CSV_PATH.read_bytes(), "OFFICIAL",
                              config.DEV_SEED, config.DEV_SEED)
    assert hashlib.sha256(muestra_dev).hexdigest() != manifest["sample_sha256"]


def test_src_no_permite_aleatoriedad_sin_semilla():
    """random_state=None o np.random sin semilla en src/ rompen la garantía."""
    patron_random_state_none = re.compile(r"random_state\s*=\s*None")
    patron_np_random = re.compile(r"np\.random\.")
    patron_np_random_sembrado = re.compile(r"np\.random\.(seed|default_rng)\s*\(\s*\d")
    hallazgos = []
    for ruta in sorted((config.PROJECT_ROOT / "src").rglob("*.py")):
        for numero, linea in enumerate(ruta.read_text(encoding="utf-8").splitlines(), 1):
            if patron_random_state_none.search(linea):
                hallazgos.append(f"{ruta.name}:{numero} random_state=None -> {linea.strip()}")
            if patron_np_random.search(linea) and not patron_np_random_sembrado.search(linea):
                hallazgos.append(f"{ruta.name}:{numero} np.random sin semilla -> {linea.strip()}")
    assert not hallazgos, "Aleatoriedad sin semilla en src/:\n" + "\n".join(hallazgos)
