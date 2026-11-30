"""Configuration for hdf5-zarr-serve: the HDF5 detection rules (data_paths,
pixel_size_sources).

The packaged defaults (defaults.yaml) apply unless the server is started with
``--config FILE``; that file is merged onto the defaults and becomes the
configuration for the whole process. Only the keys it sets change; a list
replaces the default list wholesale.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml

_DEFAULTS_FILE = Path(__file__).parent / "defaults.yaml"

# The process's configuration, parsed once
_cache: Optional[dict] = None


def load_config(config_path: Optional[str] = None) -> dict:
    """The configuration: the defaults, merged with ``config_path`` when given.

    Loading with a path replaces the process's configuration, so every later
    ``load_config()`` (e.g. in each file's mapper) sees the override.
    """
    global _cache
    if _cache is not None and config_path is None:
        return _cache

    with open(_DEFAULTS_FILE) as fh:
        config = yaml.safe_load(fh)
    if config_path is not None:
        p = Path(config_path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        with open(p) as fh:
            _deep_merge(config, yaml.safe_load(fh) or {})
        print(f"[config] loaded overrides from {p}", flush=True)
    _cache = config
    return config


def _deep_merge(base: dict, overrides: dict) -> None:
    """Merge *overrides* into *base* in-place.

    Dicts are merged recursively; all other types (including lists) replace
    the base value wholesale.
    """
    for key, value in overrides.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
