"""実験コードの指紋。結果の再開は、この指紋（と設定・教材）が同じときだけ許す。"""
import hashlib
import platform
from pathlib import Path

HERE = Path(__file__).resolve().parent


def code_fingerprint(extra_versions=None):
    """語彙づくり・評価に関わるソース（experiments/*.py と frogtok パッケージの *.py）の SHA256 と、主要ライブラリの版。"""
    import frogtok
    files = sorted(HERE.glob('*.py')) + sorted(Path(frogtok.__file__).resolve().parent.glob('*.py'))
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode() + b'\0' + f.read_bytes() + b'\0')
    import numpy
    versions = {'python': platform.python_version(), 'numpy': numpy.__version__, 'frogtok': frogtok.__version__}
    versions.update(extra_versions or {})
    return {'sources_sha256': h.hexdigest(), 'versions': versions}
