"""Pruebas del muestreo DEV con datos artificiales exclusivamente de prueba."""
import numpy as np
import pandas as pd
import io
import zipfile
from src import data_loader
from src.data_understanding import stratified_sample


def test_sample_is_reproducible_stratified_and_preserves_rows():
    data = pd.DataFrame({"shares": [1000, 2000] * 50, "url": [f"u{i}" for i in range(100)]})
    a = stratified_sample(data, seed=7319)
    b = stratified_sample(data, seed=7319)
    assert a["source_row_id"].tolist() == b["source_row_id"].tolist()
    assert len(a) == 80 and a["source_row_id"].is_unique
    assert (a["is_popular"] == 1).sum() == 40
    assert np.array_equal(a["shares"].to_numpy(), data.iloc[a["source_row_id"]]["shares"].to_numpy())


def test_download_and_load_strips_headers_and_preserves_names(tmp_path, monkeypatch):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("OnlineNewsPopularity/OnlineNewsPopularity.csv", "url, shares\na,1399\nb,1400\n")
        z.writestr("OnlineNewsPopularity/OnlineNewsPopularity.names", "Documentación")
    payload = archive.getvalue()
    monkeypatch.setattr(data_loader, "RAW_DATA_DIR", tmp_path)
    monkeypatch.setattr(data_loader, "RAW_CSV_PATH", tmp_path / "OnlineNewsPopularity.csv")
    monkeypatch.setattr(data_loader, "urlopen", lambda url, timeout: io.BytesIO(payload))
    frame = data_loader.load_raw_dataset(add_binary_target=True)
    assert frame.columns.tolist() == ["url", "shares", "is_popular"]
    assert frame.is_popular.tolist() == [0, 1]
    assert (tmp_path / "OnlineNewsPopularity.names").read_text() == "Documentación"
