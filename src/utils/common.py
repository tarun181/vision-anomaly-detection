import os
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "data.yaml"

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

def get_categories():
    """
    Returns a list of categories to process.
    If cfg.categories == 'all', scans dataset_path for subdirectories.
    """
    if config["categories"] == "all":
        # Scan folder for directories only
        p = config["dataset_path"]
        categories = [d for d in os.listdir(p) if os.path.isdir(os.path.join(p, d))]
        # Sort to ensure consistent order across runs
        return sorted(categories)
    else:
        # User provided a specific list in yaml
        return config["categories"]