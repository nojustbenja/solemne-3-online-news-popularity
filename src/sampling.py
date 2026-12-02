"""Deterministic local samples with integrity checks, not proof of authenticity.

Hashes and self-declared manifests do not establish source authenticity or group
membership. Official group confirmation must come from an external human process.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parameters(mode, seed, group, confirmed):
    if mode not in ('DEV', 'OFFICIAL'):
        raise ValueError('mode must be DEV or OFFICIAL')
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError('seed must be an integer in the random-state range')
    if type(confirmed) is not bool:
        raise ValueError('group_confirmed must be a boolean')
    if mode == 'OFFICIAL':
        if not confirmed or type(group) is not int or group != seed:
            raise ValueError('OFFICIAL requires explicit confirmation and group == seed')
    elif group is not None:
        raise ValueError('DEV has no official group')


def _make(raw_bytes, mode, seed, group):
    df = pd.read_csv(io.BytesIO(raw_bytes))
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any() or 'source_row_id' in df or 'is_popular' in df or 'shares' not in df:
        raise ValueError('invalid or ambiguous source columns')
    shares = pd.to_numeric(df['shares'], errors='raise')
    if shares.isna().any() or not shares.map(lambda x: float('-inf') < x < float('inf') and x >= 0).all():
        raise ValueError('shares must be finite, nonnegative numbers')
    df['shares'] = shares
    df['is_popular'] = (shares >= 1400).astype(int)
    df.index = pd.RangeIndex(len(df), name='source_row_id')
    selected, _ = train_test_split(df, train_size=0.8, stratify=df['is_popular'], random_state=seed)
    sample = selected.to_csv(index=True, lineterminator='\n').encode('utf-8')
    counts = lambda frame: {str(k): int((frame['is_popular'] == k).sum()) for k in (0, 1)}
    manifest = {
        'manifest_version': 1, 'sampling_procedure_version': 'stratified-80-v1', 'mode': mode, 'official_group_number': group,
        'group_confirmed': mode == 'OFFICIAL',
        'seed': seed, 'source_sha256': _digest(raw_bytes), 'sample_sha256': _digest(sample),
        'source_row_ids': [int(i) for i in selected.index],
        'stratification': {'column': 'is_popular', 'threshold': 1400, 'train_size': 0.8},
        'method': {'name': 'sklearn.model_selection.train_test_split', 'sklearn_version': sklearn.__version__, 'pandas_version': pd.__version__},
        'population_size': len(df), 'sample_size': len(selected),
        'population_classes': counts(df), 'sample_classes': counts(selected),
    }
    return selected, sample, manifest


def _comparable(manifest):
    """Drop library versions: samples are checked by IDs and bytes, not by pip versions."""
    manifest = json.loads(json.dumps(manifest))
    if isinstance(manifest.get('method'), dict):
        manifest['method'].pop('sklearn_version', None)
        manifest['method'].pop('pandas_version', None)
    return manifest


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')


def _same_manifest(path, manifest):
    try:
        return _json_bytes(_comparable(json.loads(Path(path).read_bytes()))) == _json_bytes(_comparable(manifest))
    except ValueError:
        return False


def generate_sample(raw_path: Path, sample_path: Path, manifest_path: Path, *, mode: str, seed: int, group_number: int | None = None, group_confirmed: bool = False) -> dict:
    _parameters(mode, seed, group_number, group_confirmed)
    paths = [Path(p).resolve() for p in (raw_path, sample_path, manifest_path)]
    if len(set(paths)) != 3:
        raise ValueError('source, sample and manifest paths must differ')
    _, sample, manifest = _make(paths[0].read_bytes(), mode, seed, group_number)
    outputs = [(paths[1], sample), (paths[2], _json_bytes(manifest))]
    for path, data in outputs:
        if path.exists() and path.read_bytes() != data and not _same_manifest(path, manifest):
            raise FileExistsError(f'refusing to overwrite different file: {path}')
    for path, data in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path == paths[2] and path.exists() and _same_manifest(path, manifest):
            continue
        try:
            with path.open('xb') as f:
                f.write(data)
        except FileExistsError:
            if path.read_bytes() != data:
                raise
    return manifest


def verify_sample(raw_path, sample_path, manifest_path, *, expected_mode, expected_seed, expected_group_number=None, group_confirmed=False) -> pd.DataFrame:
    _parameters(expected_mode, expected_seed, expected_group_number, group_confirmed)
    raw_bytes = Path(raw_path).read_bytes()
    actual_sample = Path(sample_path).read_bytes()
    try:
        actual_manifest = json.loads(Path(manifest_path).read_bytes(), object_pairs_hook=_unique_pairs)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError('invalid manifest') from exc
    frame, regenerated_sample, expected_manifest = _make(raw_bytes, expected_mode, expected_seed, expected_group_number)
    if _json_bytes(_comparable(actual_manifest)) != _json_bytes(_comparable(expected_manifest)):
        raise ValueError('manifest does not match regenerated provenance')
    if actual_sample != regenerated_sample or _digest(actual_sample) != expected_manifest['sample_sha256']:
        raise ValueError('sample does not match regenerated data')
    return frame


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate manifest key')
        result[key] = value
    return result
