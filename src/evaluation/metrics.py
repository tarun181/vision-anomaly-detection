import torch
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt
from tqdm import tqdm
import faiss
from scipy.ndimage import gaussian_filter


def evaluate_autoencoder(model, test_loader, device):
    """
    Evaluates Autoencoder and returns dict of metrics + figures.
    """
    model.eval()

    all_img_labels = []
    all_img_scores = []
    all_pixel_labels = []
    all_pixel_scores = []

    print("Evaluating...")
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)  # [B, 1, H, W]
            labels = batch['label'].numpy()  # [B]

            # 1. Reconstruct
            outputs = model(images)

            # 2. Calculate Anomaly Map (Pixel-wise MSE)
            # [B, 3, H, W] -> [B, 1, H, W]
            anomaly_map = torch.mean((images - outputs) ** 2, dim=1, keepdim=True)

            # 3. Image-Level Score: Max value in the anomaly map
            batch_img_scores = torch.amax(anomaly_map, dim=(1, 2, 3)).cpu().numpy()

            all_img_scores.extend(batch_img_scores)
            all_img_labels.extend(labels)

            # 4. Pixel-Level Scores (Flatten)
            # Warning: High memory usage. In full prod, calculate mainly on CPU or chunks.
            all_pixel_scores.extend(anomaly_map.cpu().numpy().flatten())
            all_pixel_labels.extend(masks.cpu().numpy().flatten())

    # --- Compute Metrics ---

    # 1. Image AUROC
    try:
        img_auroc = roc_auc_score(all_img_labels, all_img_scores)
    except ValueError:
        img_auroc = 0.0  # Handle edge cases if batch has only one class

    # 2. Pixel AUROC
    try:
        pixel_auroc = roc_auc_score(all_pixel_labels, all_pixel_scores)
    except (ValueError, MemoryError):
        print("Warning: Could not compute Pixel AUROC (OOM or single class).")
        pixel_auroc = 0.0

    # 3. Generate ROC Curve Plot
    fpr, tpr, _ = roc_curve(all_img_labels, all_img_scores)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f'AUROC: {img_auroc:.4f}')
    ax.plot([0, 1], [0, 1], 'k--')
    ax.set_title(f'Image ROC')
    ax.legend()
    plt.close(fig)

    return {
        "image_auroc": img_auroc,
        "pixel_auroc": pixel_auroc,
        "roc_curve_fig": fig
    }


def evaluate_patchcore(model, index, test_loader, device):
    """
    Evaluates PatchCore using FAISS index.
    """
    model.eval()
    all_img_labels = []
    all_img_scores = []
    all_pixel_labels = []
    all_pixel_scores = []

    print("Evaluating PatchCore...")
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            images = batch['image'].to(device)
            masks = batch['mask'].cpu().numpy()  # [B, 1, H, W]
            labels = batch['label'].numpy()

            # 1. Extract Test Features
            features = model(images)
            embedding = model.embed(features)  # [B, C, H, W]
            B, C, H, W = embedding.shape

            # 2. Query FAISS
            # Reshape: [B*H*W, C]
            query_vectors = embedding.permute(0, 2, 3, 1).reshape(-1, C).cpu().numpy()

            # Find nearest neighbor distance (D) and index (I)
            # D shape: [N_query, 1]
            D, _ = index.search(query_vectors, 1)

            # 3. Reshape Distances back to Image Map
            # [B*H*W] -> [B, H, W]
            anomaly_map = D.reshape(B, H, W)

            # 4. Upsample Anomaly Map to original Image Size (224x224)
            # We use bilinear interpolation
            anomaly_map_t = torch.tensor(anomaly_map).unsqueeze(1)  # [B, 1, H, W]
            anomaly_map_resized = torch.nn.functional.interpolate(
                anomaly_map_t, size=(224, 224), mode='bilinear', align_corners=False
            )
            anomaly_map_np = anomaly_map_resized.squeeze().cpu().numpy()

            # 5. Gaussian Blur (Smoothing) - Crucial for high Pixel AUROC
            for i in range(B):
                anomaly_map_np[i] = gaussian_filter(anomaly_map_np[i], sigma=4)

            # 6. Scores
            # Image Score = Max value in the map
            img_scores = np.max(anomaly_map_np.reshape(B, -1), axis=1)

            all_img_scores.extend(img_scores)
            all_img_labels.extend(labels)

            # Flatten for pixel metrics (Subsample if OOM)
            all_pixel_scores.extend(anomaly_map_np.flatten())
            all_pixel_labels.extend(masks.flatten())

    # --- Metrics ---
    img_auroc = roc_auc_score(all_img_labels, all_img_scores)
    try:
        pixel_auroc = roc_auc_score(all_pixel_labels, all_pixel_scores)
    except:
        pixel_auroc = 0.0

    # ROC Curve
    fpr, tpr, _ = roc_curve(all_img_labels, all_img_scores)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f'AUROC: {img_auroc:.4f}')
    ax.plot([0, 1], [0, 1], 'k--')
    ax.set_title(f'PatchCore ROC')
    ax.legend()
    plt.close(fig)

    return {
        "image_auroc": img_auroc,
        "pixel_auroc": pixel_auroc,
        "roc_curve_fig": fig
    }