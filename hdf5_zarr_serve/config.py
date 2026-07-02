"""Configuration loading for hdf5-zarr-serve.

Config resolution:
  1. Built-in defaults (hdf5_zarr_serve/defaults.yaml, packaged with the library)
  2. Overrides from a file passed *explicitly* via --config (nothing is
     auto-discovered from the working directory)

User config is shallow-merged onto defaults: only the keys you specify are
overridden; everything else falls back to the packaged defaults.  Lists are
replaced wholesale, not extended — so if you override pixel_size_sources you
get exactly the list you wrote, not your list plus the defaults.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml

_DEFAULTS_FILE = Path(__file__).parent / "defaults.yaml"

# Module-level cache so the file is only parsed once per process
_cache: Optional[dict] = None


def load_config(config_path: Optional[str] = None, *, force_reload: bool = False) -> dict:
    """Return the merged configuration dict.

    Parameters
    ----------
    config_path:
        Explicit path to a YAML override file.
    force_reload:
        Bypass the in-process cache (useful in tests).
    """
    global _cache
    if _cache is not None and not force_reload and config_path is None:
        return _cache

    with open(_DEFAULTS_FILE) as fh:
        config = yaml.safe_load(fh)

    if config_path is not None:
        p = Path(config_path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        with open(p) as fh:
            overrides = yaml.safe_load(fh) or {}
        _deep_merge(config, overrides)
        print(f"[config] loaded overrides from {p}", flush=True)

    if config_path is None:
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
