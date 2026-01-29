import os
import glob
import torch
import yaml
from PIL import Image
from pathlib import Path
from src.utils.common import get_categories
from torch.utils.data import Dataset, DataLoader, random_split, ConcatDataset
from src.preprocessing.transforms import get_transforms


class MVTecDataset(Dataset):
    def __init__(self, root_dir, category, transform=None, mask_transform=None, mode="train"):
        self.transform = transform
        self.mask_transform = mask_transform
        self.mode = mode
        self.root_dir = root_dir
        self.category = category

        base_path = os.path.join(root_dir, category)
        if not os.path.exists(base_path):
            raise FileNotFoundError(f"Category '{category}' not found in {root_dir}")

        if self.mode == "train":
            # Train only on good images
            self.image_paths = sorted(glob.glob(os.path.join(base_path, "train", "good", "*.png")))
        else:
            # Test on all (good + defects)
            self.image_paths = sorted(glob.glob(os.path.join(base_path, "test", "*", "*.png")))
            self.gt_dir = os.path.join(base_path, "ground_truth")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        # Label: 0 = Good, 1 = Anomaly
        dir_name = os.path.basename(os.path.dirname(img_path))
        is_anomaly = 0 if dir_name == "good" else 1

        # Mask Handling
        mask = None
        if self.mode == 'test' and is_anomaly == 1:
            gt_folder = dir_name
            img_name = os.path.basename(img_path)
            mask_name = img_name.replace(".png", "_mask.png")
            mask_path = os.path.join(self.gt_dir, gt_folder, mask_name)

            if os.path.exists(mask_path):
                mask_img = Image.open(mask_path).convert("L")
                if self.mask_transform:
                    mask = self.mask_transform(mask_img)
            else:
                # Fallback
                mask = torch.zeros((1, image.shape[1], image.shape[2]))
        else:
            # Normal images or Train mode -> Black Mask
            mask = torch.zeros((1, image.shape[1], image.shape[2]))

        return {
            "image": image,
            "mask": mask,
            "label": is_anomaly,
            "path": img_path
        }

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "data.yaml"

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)


def get_dataloaders():
    """
    Now accepts 'category' explicitly to support looping in main.py
    """
    train_tf, test_tf, mask_tf = get_transforms()

    batch_size = config["batch_size"]
    num_workers = config["num_workers"]

    categories = get_categories()
    print(f"Loading data for categories: {categories}")

    all_train_datasets = []
    all_val_datasets = []
    all_test_datasets = []

    for category in categories:
        full_train = MVTecDataset(
            root_dir=config["dataset_path"],
            category=category,
            transform=train_tf,
            mode="train"
        )

        val_size = int(len(full_train) * config["validation_split"])
        train_size = len(full_train) - val_size

        train_ds, val_ds = random_split(
            full_train, [train_size, val_size],
            generator=torch.Generator().manual_seed(42)
        )

        all_train_datasets.append(train_ds)
        all_val_datasets.append(val_ds)

        all_test_datasets.append(
            MVTecDataset(
                root_dir=config["dataset_path"],
                category=category,
                transform=test_tf,
                mask_transform=mask_tf,
                mode="test"
            )
        )

    unified_train_ds = ConcatDataset(all_train_datasets)
    unified_val_ds = ConcatDataset(all_val_datasets)
    unified_test_ds = ConcatDataset(all_test_datasets)

    print(f"Unified Data Loaded: Train={len(unified_train_ds)}, Val={len(unified_val_ds)}, Test={len(unified_test_ds)}")

    # 5. Create Loaders
    train_loader = DataLoader(unified_train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(unified_val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(unified_test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader