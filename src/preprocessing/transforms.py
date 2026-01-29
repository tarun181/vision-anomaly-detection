import torchvision.transforms as T
from pathlib import Path
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "data.yaml"

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

def get_transforms():
    """
    Returns:
        train_transform: For training images (Resize, Normalize)
        test_transform: For test images (Resize, Normalize)
        mask_transform: For Ground Truth masks (Resize, No Normalize)
    """

    mean = config["pixel_stats"]["mean"]
    std = config["pixel_stats"]["std"]
    size = config["image_size"]

    # 1. Base Image Transform (Resize + Normalize)
    # used for both Train and Test images
    base_transform = T.Compose([
        T.Resize((size, size)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])

    # 2. Mask Transform (Resize + ToTensor)
    # precise resizing to match image output
    # Interpolation NEAREST is crucial for masks to keep values 0 or 1 (no blurring)
    mask_transform = T.Compose([
        T.Resize((size, size), interpolation=T.InterpolationMode.NEAREST),
        T.ToTensor(),
    ])

    return base_transform, base_transform, mask_transform
