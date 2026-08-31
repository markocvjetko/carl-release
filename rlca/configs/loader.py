"""
Config loading utilities.

Simple helpers for loading and merging YAML configs.

Usage:
    from rlca.configs.loader import load_config, get_config_path

    # Load by name (without .yaml extension)
    config = load_config("config_maze")

    # Load by path
    config = load_config("/path/to/config.yaml")

    # Get full path
    path = get_config_path("config_maze")
"""

from pathlib import Path
from typing import Union, Dict, Any, Optional
import yaml


def get_config_dir() -> Path:
    """Get the configs directory path."""
    return Path(__file__).parent


def get_config_path(name_or_path: str) -> Path:
    """
    Resolve config name or path to absolute path.

    Args:
        name_or_path: Either a config name (without .yaml) or a path

    Returns:
        Resolved Path object

    Examples:
        get_config_path("config_maze")  # -> /path/to/rlca/configs/config_maze.yaml
        get_config_path("config.yaml")  # -> /path/to/rlca/configs/config.yaml
        get_config_path("/abs/path.yaml")  # -> /abs/path.yaml
    """
    path = Path(name_or_path)

    # Already absolute
    if path.is_absolute():
        return path

    config_dir = get_config_dir()

    # Try exact name first
    if (config_dir / name_or_path).exists():
        return config_dir / name_or_path

    # Try with .yaml extension
    yaml_path = config_dir / f"{name_or_path}.yaml"
    if yaml_path.exists():
        return yaml_path

    # Return the yaml path even if it doesn't exist (let caller handle error)
    return yaml_path


def load_config(name_or_path: str) -> Dict[str, Any]:
    """
    Load config from YAML file.

    Args:
        name_or_path: Config name (without .yaml) or path to file

    Returns:
        Config dictionary

    Examples:
        config = load_config("config_maze")
        config = load_config("config.yaml")
        config = load_config("/path/to/config.yaml")
    """
    path = get_config_path(name_or_path)

    if not path.exists():
        available = list_configs()
        raise FileNotFoundError(
            f"Config file not found: {path}\n"
            f"Available configs: {available}"
        )

    with open(path) as f:
        return yaml.safe_load(f)


def list_configs() -> list:
    """
    List available config files in the configs directory.

    Returns:
        List of config names (without .yaml extension)
    """
    config_dir = get_config_dir()
    configs = []
    for f in config_dir.glob("*.yaml"):
        configs.append(f.stem)
    return sorted(configs)


def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deep merge override into base config.

    Values in override take precedence. Nested dicts are merged recursively.

    Args:
        base: Base configuration
        override: Override values

    Returns:
        Merged configuration

    Example:
        base = {"training": {"lr": 0.001, "batch_size": 32}}
        override = {"training": {"lr": 0.01}}
        result = merge_configs(base, override)
        # result = {"training": {"lr": 0.01, "batch_size": 32}}
    """
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value
    return result


def load_config_with_base(name_or_path: str, base_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Load config with optional base config inheritance.

    If the config contains a '_base' key, it will automatically load and merge
    with that base config. You can also explicitly specify a base config.

    Args:
        name_or_path: Config to load
        base_name: Optional explicit base config name

    Returns:
        Merged configuration
    """
    config = load_config(name_or_path)

    # Check for _base key in config
    base_key = config.pop('_base', None)
    if base_name:
        base_key = base_name

    if base_key:
        base_config = load_config(base_key)
        config = merge_configs(base_config, config)

    return config
