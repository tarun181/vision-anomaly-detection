import ssl
ssl._create_default_https_context = ssl._create_unverified_context
from omegaconf import OmegaConf
from src.utils.common import load_config, get_categories
from src.training.train_patchcore import train_patchcore
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", type=str, default="all", help="Specific category or 'all'")
    args = parser.parse_args()

    # Load Configs
    cfg = OmegaConf.create({
        "data": load_config("configs/data.yaml"),
        "model": load_config("configs/model.yaml"),
        "training": load_config("configs/training.yaml")
    })

    if args.category != "all":
        categories = [args.category]
    else:
        categories = get_categories(cfg.data)

    print(f"Processing PatchCore for: {categories}")

    for cat in categories:
        train_patchcore(cfg, cat)