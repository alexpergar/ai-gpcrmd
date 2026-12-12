"""
Utility functions for the alphagpcr project.
This module includes functions to get the project root directory and load the
configuration file with absolute paths.
"""


import yaml
from pathlib import Path


def get_project_root() -> Path:
    """
    Returns the root directory of the project.
    Returns:
        Path: The root directory of the project.
    """
    # Start from the location of this file (utils.py)
    return Path(__file__).resolve().parent.parent.parent


def load_root_config() -> dict:
    """
    Loads the config.yaml and converts relative paths to absolute Path objects.
    Returns:
        dict: Configuration dictionary with absolute paths.
    """
    root = get_project_root()
    config_path = root / "config.yaml"
    
    if not config_path.exists():
        raise FileNotFoundError(
            f"Expected config.yaml at {config_path.absolute()}\n"
            f"Check if the file is in the root folder, not the subfolder."
        )

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    for key, value in config["paths"].items():
        config["paths"][key] = root / value

    for key, value in config["software"].items():
        config["software"][key] = value

    for key, value in config["configs"].items():
        config["configs"][key] = root / value
            
    return config


def load_analysis_config(config: dict, config_path: str) -> dict:
    """
    Loads an analysis-specific config.yaml and merges it into the main config.
    Args:
        config (dict): Configuration dictionary from load_root_config().
        config_path (str): Path to the analysis-specific config.yaml file.
    Returns:
        dict: Configuration dictionary with "analysis" key populated.
    Raises:
        FileNotFoundError: If the analysis config file does not exist.
    """
    analysis_path = Path(config_path)
    
    if not analysis_path.exists():
        raise FileNotFoundError(
            f"Expected analysis config at {analysis_path.absolute()}"
        )
    
    with open(analysis_path, "r") as f:
        analysis_config = yaml.safe_load(f)
    
    config["analysis"] = analysis_config

    root = get_project_root()
    for key, value in config["analysis"]["paths"].items():
        config["analysis"]["paths"][key] = root / value

    return config