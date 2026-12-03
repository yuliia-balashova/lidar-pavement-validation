"""Shared, lossless CSV identities and reproducibility fingerprints."""
from pathlib import Path
import hashlib
import json
import pandas as pd

IDENTITY_DTYPES = {k: str for k in ('patch_id', 'section', 'split_id', 'fold')}


def read_csv(path, **kwargs):
    dtype = {**IDENTITY_DTYPES, **kwargs.pop('dtype', {})}
    return pd.read_csv(path, dtype=dtype, float_precision='round_trip', **kwargs)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def source_fingerprint(paths):
    return fingerprint({Path(p).name: sha256(p) for p in paths})
