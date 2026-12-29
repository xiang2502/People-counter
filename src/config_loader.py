#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Configuration loader for People Counter E-Gates.

Loads etc/config.json and etc/zones.json with dot-access support
and environment variable overrides.

Usage:
    config = ConfigLoader("etc/config.json")
    print(config.detector.weights)          # "weights/yolox_tiny.pth"
    print(config.sensor.floor_distance_mm)  # 2800
    zones = config.load_zones()             # dict from etc/zones.json
"""

import json
import os
from pathlib import Path


class DotDict(dict):
    """Dictionary with dot-notation access for nested keys."""

    def __getattr__(self, key):
        try:
            val = self[key]
        except KeyError:
            raise AttributeError(f"Config has no key '{key}'")
        if isinstance(val, dict) and not isinstance(val, DotDict):
            val = DotDict(val)
            self[key] = val
        return val

    def __setattr__(self, key, val):
        self[key] = val

    def __delattr__(self, key):
        try:
            del self[key]
        except KeyError:
            raise AttributeError(f"Config has no key '{key}'")


class ConfigLoader(DotDict):
    """
    Loads JSON config with environment variable overrides.

    Env overrides use the pattern: EGATE_<SECTION>_<KEY>=value
    Example: EGATE_DETECTOR_DEVICE=cuda:0 overrides detector.device
    """

    def __init__(self, config_path="etc/config.json"):
        super().__init__()

        # Resolve path relative to project root
        self._project_root = self._find_project_root(config_path)
        config_path = Path(config_path)
        if not config_path.is_absolute():
            config_path = self._project_root / config_path

        self._config_path = config_path

        # Load JSON
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f) or {}

        # Remove JSON schema reference if present
        data.pop("$schema", None)

        self.update(data)

        # Apply environment variable overrides
        self._apply_env_overrides()

    def _find_project_root(self, config_path):
        """Find project root by walking up from config path or cwd."""
        search = Path(config_path).resolve().parent if Path(config_path).is_absolute() else Path.cwd()
        for parent in [search] + list(search.parents):
            if (parent / "etc").is_dir() or (parent / "YOLOX").is_dir() or (parent / ".git").is_dir():
                return parent
        return Path.cwd()

    def _apply_env_overrides(self):
        """
        Override config values from environment variables.

        Pattern: EGATE_<SECTION>_<KEY>=value
        Example: EGATE_DETECTOR_DEVICE=cuda:0
                 EGATE_SENSOR_FLOOR_DISTANCE_MM=3000
        """
        prefix = "EGATE_"
        for env_key, env_val in os.environ.items():
            if not env_key.startswith(prefix):
                continue

            parts = env_key[len(prefix):].lower().split("_")
            if len(parts) < 2:
                continue

            # First part is section
            section = parts[0]
            # Remaining parts joined as key
            key = "_".join(parts[1:])

            if section in self and isinstance(self[section], dict):
                # Type cast based on existing value
                existing = self[section].get(key)
                if existing is not None:
                    try:
                        if isinstance(existing, bool):
                            parsed_val = env_val.lower() in ("true", "1", "yes")
                        elif isinstance(existing, int):
                            parsed_val = int(env_val)
                        elif isinstance(existing, float):
                            parsed_val = float(env_val)
                        elif isinstance(existing, list):
                            parsed_val = json.loads(env_val)
                        else:
                            parsed_val = env_val
                        self[section][key] = parsed_val
                    except (ValueError, json.JSONDecodeError):
                        self[section][key] = env_val
                else:
                    self[section][key] = env_val

    def load_zones(self):
        """
        Load zones configuration from etc/zones.json.

        Returns:
            dict: Parsed zones JSON content.
        """
        zones_path = self.counting.get("zones_file", "etc/zones.json")
        zones_path = Path(zones_path)
        if not zones_path.is_absolute():
            zones_path = self._project_root / zones_path

        if not zones_path.exists():
            raise FileNotFoundError(f"Zones file not found: {zones_path}")

        with open(zones_path, "r", encoding="utf-8") as f:
            return json.load(f)

    @property
    def config_path(self):
        """Path of the loaded config file."""
        return self._config_path

    @property
    def project_root(self):
        """Return the resolved project root directory."""
        return self._project_root

    def get(self, key, default=None):
        """Safe get with DotDict wrapping for nested dicts."""
        val = super().get(key, default)
        if isinstance(val, dict) and not isinstance(val, DotDict):
            val = DotDict(val)
        return val
