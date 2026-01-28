from omegaconf import OmegaConf
from src.utils.common import load_config, get_categories
from src.training.train_autoencoder import train_category
import argparse

# --- ENTRY POINT GUARD (CRITICAL FOR WINDOWS) ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", type=str, default="all", help="Specific category or 'all'")
    args = parser.parse_args()

    # 1. Load Configs into a Structured Namespace
    # Instead of merging flat, we nest them: cfg.data, cfg.model, cfg.training
    cfg = OmegaConf.create({
        "data": load_config("configs/data.yaml"),
        "model": load_config("configs/model.yaml"),
        "training": load_config("configs/training.yaml")
    })

    # 2. Determine categories
    # Note: We now access 'cfg.data' because of the nesting above
    if args.category != "all":
        categories = [args.category]
    else:
        # We pass the data sub-config to get_categories
        categories = get_categories(cfg.data)

    print(f"Processing Categories: {categories}")

    for cat in categories:
        train_category(cfg, cat)