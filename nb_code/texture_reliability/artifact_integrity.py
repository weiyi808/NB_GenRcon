"""Verify immutable published artifact manifests before interpreting their contents."""
from pathlib import Path

from .protocol_v2 import hash_file


def verify_artifacts(directory,report,field='artifacts'):
    root = Path(directory)
    files = report.get(field)
    if not isinstance(files,dict) or not files:
        raise ValueError(f'missing nonempty {field} manifest')
    for name,digest in files.items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('artifact path must stay within its publication directory')
        path = root/relative
        if not path.is_file() or hash_file(path)!=digest:
            raise ValueError(f'artifact digest mismatch: {name}')
