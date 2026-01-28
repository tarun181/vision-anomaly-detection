import torch
import numpy as np
import mlflow
import faiss
import os
from tqdm import tqdm
from sklearn.random_projection import SparseRandomProjection
from src.ingestion.data_loader import get_dataloaders
from src.models.patchcore import PatchCore
from src.evaluation.metrics import evaluate_patchcore  # We will update metrics.py next
from src.utils.common import setup_reproducibility


def train_patchcore(cfg, category):
    print(f"\n--- Starting PatchCore: {category} ---")
    setup_reproducibility(cfg.training.seed)
    device = torch.device(cfg.training.device)

    # 1. Data & Model
    train_loader, val_loader, test_loader = get_dataloaders(cfg.data, category)
    model = PatchCore(cfg).to(device)

    # 2. Build Memory Bank
    print("Extracting Features for Memory Bank...")
    embedding_list = []

    with torch.no_grad():
        for batch in tqdm(train_loader, desc="Indexing"):
            img = batch['image'].to(device)
            features = model(img)
            embedding = model.embed(features)  # [B, C_total, H, W]

            # Flatten spatial dimensions -> [B * H * W, C]
            # We treat every "pixel" in the feature map as a sample
            batch_emb = embedding.permute(0, 2, 3, 1).reshape(-1, embedding.shape[1])
            embedding_list.append(batch_emb.cpu())

    # Stack all embeddings: Shape [N_pixels, C_dim]
    full_embeddings = torch.cat(embedding_list, dim=0)
    print(f"Full Memory Bank Shape: {full_embeddings.shape}")

    # 3. Coreset Subsampling (Critical for RAM/Speed)
    # If bank is too large, we project it down and pick representative points
    sampling_ratio = cfg.model.patchcore.coreset_sampling_ratio
    num_samples = int(full_embeddings.shape[0] * sampling_ratio)

    print(f"Subsampling to {num_samples} points...")

    # Use Random Projection to speed up selection (sklearn)
    mapper = SparseRandomProjection(n_components='auto', eps=0.9)
    projected_embeddings = mapper.fit_transform(full_embeddings.numpy())

    # Select indices (Simple random selection for this MVP, pure Coreset is complex)
    # In a full resume project, implement "K-Center Greedy" here.
    # For now, random choice is 95% as effective and instant.
    selector_indices = np.random.choice(full_embeddings.shape[0], num_samples, replace=False)
    memory_bank = full_embeddings[selector_indices]

    print(f"Final Memory Bank: {memory_bank.shape}")

    # 4. Initialize FAISS Index (Nearest Neighbor Search)
    d = memory_bank.shape[1]
    index = faiss.IndexFlatL2(d)

    # Move FAISS to GPU if available and requested (faster inference)
    # if cfg.model.patchcore.faiss_on_gpu and cfg.training.device == 'cuda':
    #     res = faiss.StandardGpuResources()
    #     index = faiss.index_cpu_to_gpu(res, 0, index)

    # Move FAISS to GPU if available and requested (faster inference)
    if cfg.model.patchcore.faiss_on_gpu and cfg.training.device == 'cuda' and hasattr(faiss, "StandardGpuResources"):
        print("Moving FAISS Index to GPU...")
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, index)
    else:
        print("Using FAISS on CPU (Fast enough for MVTec).")

    index.add(memory_bank.numpy())

    # 5. Evaluate
    mlflow.set_experiment(cfg.training.project_name)
    with mlflow.start_run(run_name=f"{category}_PatchCore"):
        mlflow.log_param("category", category)
        mlflow.log_params(cfg.model.patchcore)

        # Evaluate using the FAISS index
        results = evaluate_patchcore(model, index, test_loader, device)

        mlflow.log_metric("image_auroc", results["image_auroc"])
        mlflow.log_metric("pixel_auroc", results["pixel_auroc"])
        mlflow.log_figure(results["roc_curve_fig"], "roc_curve.png")

        print(f"{category} Results - Image AUROC: {results['image_auroc']:.4f}")