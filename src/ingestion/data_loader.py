import os
import glob
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
from omegaconf import DictConfig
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


def get_dataloaders(cfg: DictConfig, category: str):
    """
    Now accepts 'category' explicitly to support looping in main.py
    """
    train_tf, test_tf, mask_tf = get_transforms(cfg)

    # 1. Full Train Set
    full_train = MVTecDataset(
        root_dir=cfg.dataset_path,
        category=category,
        transform=train_tf,
        mode="train"
    )

    # 2. Validation Split
    val_size = int(len(full_train) * cfg.validation_split)
    train_size = len(full_train) - val_size
    train_dataset, val_dataset = random_split(
        full_train, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # 3. Test Set
    test_dataset = MVTecDataset(
        root_dir=cfg.dataset_path,
        category=category,
        transform=test_tf,
        mask_transform=mask_tf,
        mode="test"
    )

    # 4. Loaders
    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    return train_loader, val_loader, test_loader