"""Regresión de ratificación humana, con acuerdos de prueba ficticios aislados."""
import json
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from src import config, modeling
from src.modeling import load_ratified_criterion
from src.sampling import generate_sample


def criterion():
    return {"version": "1.0", "target": "is_popular", "source_target": "shares",
            "popularity_threshold": 1400, "positive_rule": "shares >= 1400",
            "recall_pos": 0.7, "f1_macro": 0.65, "selection_metric": "f1_macro",
            "ratification_status": "pendiente", "agreement_date": None,
            "agreement_reference": None}


def test_unratified_and_bare_boolean_are_rejected(tmp_path):
    path = tmp_path / "criterion.json"
    data = criterion()
    data["confirmed"] = True
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="ratific"):
        load_ratified_criterion(path)


def test_official_requires_matching_manifest_and_human_record(tmp_path, monkeypatch):
    raw = tmp_path / "raw.csv"
    sample = tmp_path / "sample.csv"
    manifest = tmp_path / "sample_manifest.json"
    path = tmp_path / "criterion.json"
    pd.DataFrame({"shares": [1000, 2000] * 30, "num_imgs": range(60)}).to_csv(raw, index=False)
    generate_sample(raw, sample, manifest, mode="OFFICIAL", seed=20, group_number=20, group_confirmed=True)
    monkeypatch.setattr(modeling, "RAW_CSV_PATH", raw)
    monkeypatch.setattr(config, "GROUP_NUMBER", 20, raising=False)
    monkeypatch.setattr(config, "GROUP_NUMBER_CONFIRMED", True, raising=False)
    path.write_text(json.dumps(criterion()))
    args = dict(group_number=20, official_sample=sample, sample_manifest=manifest,
                criterion_path=path, preprocessor=SimpleImputer())
    with pytest.raises(ValueError, match="ratific"):
        modeling.validate_mode("OFFICIAL", **args)
    data = criterion()
    data.update(ratification_status="ratificado", agreement_date="2000-01-01", agreement_reference="fixture de prueba")
    path.write_text(json.dumps(data))
    assert modeling.validate_mode("OFFICIAL", **args) == 20
    bad = json.loads(manifest.read_text())
    bad["seed"] = 21
    manifest.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        modeling.validate_mode("OFFICIAL", **args)


def test_official_rejects_dev_sample_even_if_copied(tmp_path, monkeypatch):
    raw, sample, manifest = (tmp_path / name for name in ("raw.csv", "dev.csv", "manifest.json"))
    pd.DataFrame({"shares": [1000, 2000] * 30}).to_csv(raw, index=False)
    generate_sample(raw, sample, manifest, mode="DEV", seed=7319)
    copied = tmp_path / "official_name.csv"
    copied.write_bytes(sample.read_bytes())
    path = tmp_path / "criterion.json"
    data = criterion()
    data.update(ratification_status="ratificado", agreement_date="2000-01-01", agreement_reference="fixture de prueba")
    path.write_text(json.dumps(data))
    monkeypatch.setattr(modeling, "RAW_CSV_PATH", raw)
    monkeypatch.setattr(modeling, "DEV_SAMPLE_PATH", sample)
    monkeypatch.setattr(config, "GROUP_NUMBER", 20)
    with pytest.raises(ValueError, match="DEV"):
        modeling.validate_mode("OFFICIAL", group_number=20, official_sample=copied,
                               sample_manifest=manifest, criterion_path=path, preprocessor=SimpleImputer())


def test_confirmed_group_and_seeds_are_separate():
    assert config.GROUP_NUMBER == config.SEED == config.OFFICIAL_SEED == 20
    assert config.DEV_SEED == 7319
    assert modeling.validate_mode("DEV") == 7319


def test_official_experiment_fails_closed_without_real_role2(tmp_path, monkeypatch):
    monkeypatch.setattr(modeling, "validate_mode", lambda *a, **kw: 20)
    monkeypatch.setattr(config, "ROLE2_INTEGRATION_APPROVED", False, raising=False)
    with pytest.raises(ValueError, match="Rol 2"):
        modeling.run_experiment("OFFICIAL", group_number=20, official_sample=tmp_path / "unused.csv",
                                feature_schema={}, preprocessor=SimpleImputer())
