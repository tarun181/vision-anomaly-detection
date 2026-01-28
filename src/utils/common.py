import os
import torch
import numpy as np
import random
from omegaconf import OmegaConf

def setup_reproducibility(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def load_config(config_path):
    conf = OmegaConf.load(config_path)
    return conf

def get_categories(cfg):
    """
    Returns a list of categories to process.
    If cfg.categories == 'all', scans dataset_path for subdirectories.
    """
    if cfg.categories == "all":
        # Scan folder for directories only
        p = cfg.dataset_path
        categories = [d for d in os.listdir(p) if os.path.isdir(os.path.join(p, d))]
        # Sort to ensure consistent order across runs
        return sorted(categories)
    else:
        # User provided a specific list in yaml
        return cfg.categories