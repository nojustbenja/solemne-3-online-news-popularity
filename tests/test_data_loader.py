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


def _archive_payload(csv_text):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("OnlineNewsPopularity/OnlineNewsPopularity.csv", csv_text)
        z.writestr("OnlineNewsPopularity/OnlineNewsPopularity.names", "Documentación")
    return archive.getvalue()


def test_missing_names_file_is_restored_without_replacing_the_csv(tmp_path, monkeypatch):
    csv_path = tmp_path / "OnlineNewsPopularity.csv"
    csv_path.write_text("url, shares\na,1399\nb,1400\nc,1401\n", encoding="utf-8")
    before = csv_path.read_bytes()
    monkeypatch.setattr(data_loader, "RAW_DATA_DIR", tmp_path)
    monkeypatch.setattr(data_loader, "RAW_CSV_PATH", csv_path)
    monkeypatch.setattr(data_loader, "urlopen", lambda url, timeout: io.BytesIO(_archive_payload("url, shares\na,1399\n")))
    frame = data_loader.load_raw_dataset()
    assert frame.columns.tolist() == ["url", "shares"] and len(frame) == 3
    assert (tmp_path / "OnlineNewsPopularity.names").read_text() == "Documentación"
    assert csv_path.read_bytes() == before


def test_existing_csv_and_names_skip_the_download(tmp_path, monkeypatch):
    (tmp_path / "OnlineNewsPopularity.csv").write_text("url, shares\na,1399\n", encoding="utf-8")
    (tmp_path / "OnlineNewsPopularity.names").write_text("Documentación", encoding="utf-8")

    def forbidden_download(*args, **kwargs):
        raise AssertionError("no se debía descargar el archivo de UCI")

    monkeypatch.setattr(data_loader, "RAW_DATA_DIR", tmp_path)
    monkeypatch.setattr(data_loader, "RAW_CSV_PATH", tmp_path / "OnlineNewsPopularity.csv")
    monkeypatch.setattr(data_loader, "urlopen", forbidden_download)
    frame = data_loader.load_raw_dataset()
    assert frame.columns.tolist() == ["url", "shares"]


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
