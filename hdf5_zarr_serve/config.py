"""Configuration loading for hdf5-zarr-serve.

Search order for user config file:
  1. Path passed via --config on the CLI
  2. hdf5_zarr_serve.yaml in the current working directory
  3. .hdf5_zarr_serve.yaml in the current working directory
  4. Built-in defaults (hdf5_zarr_serve/defaults.yaml, packaged with the library)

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
_USER_CONFIG_NAMES = ["hdf5_zarr_serve.yaml", ".hdf5_zarr_serve.yaml"]

# Module-level cache so the file is only parsed once per process
_cache: Optional[dict] = None


def load_config(config_path: Optional[str] = None, *, force_reload: bool = False) -> dict:
    """Return the merged configuration dict.

    Parameters
    ----------
    config_path:
        Explicit path to a YAML override file.  When None, the CWD is searched
        for hdf5_zarr_serve.yaml / .hdf5_zarr_serve.yaml.
    force_reload:
        Bypass the in-process cache (useful in tests).
    """
    global _cache
    if _cache is not None and not force_reload and config_path is None:
        return _cache

    with open(_DEFAULTS_FILE) as fh:
        config = yaml.safe_load(fh)

    user_file = _find_user_config(config_path)
    if user_file is not None:
        with open(user_file) as fh:
            overrides = yaml.safe_load(fh) or {}
        _deep_merge(config, overrides)
        print(f"[config] loaded overrides from {user_file}", flush=True)

    if config_path is None:
        _cache = config
    return config


def _find_user_config(config_path: Optional[str]) -> Optional[Path]:
    if config_path is not None:
        p = Path(config_path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        return p
    for name in _USER_CONFIG_NAMES:
        p = Path.cwd() / name
        if p.exists():
            return p
    return None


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
