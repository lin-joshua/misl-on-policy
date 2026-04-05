from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_VENDOR_DIR = (_ROOT.parent / 'contrastive-successor-features' / 'lexa' / 'metaworld').resolve()
if not _VENDOR_DIR.exists():
    raise ImportError(f'Missing sibling metaworld checkout at {_VENDOR_DIR}.')

__path__ = [str(_VENDOR_DIR)]
