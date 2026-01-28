import torch
import torch.nn as nn
import torch.optim as optim
import mlflow
import os
from tqdm import tqdm
from src.ingestion.data_loader import get_dataloaders
from src.models.autoencoder import ConvAutoencoder
from src.evaluation.metrics import evaluate_autoencoder
from src.utils.common import setup_reproducibility


def train_category(cfg, category):
    """
    Trains one AE model for one specific category.
    """
    print(f"\n--- Starting Training: {category} ---")

    # Access training config via 'cfg.training'
    setup_reproducibility(cfg.training.seed)

    device = torch.device(cfg.training.device if torch.cuda.is_available() else "cpu")

    # --- FIX IS HERE ---
    # We pass 'cfg.data' so the loader sees 'dataset_path' at the root of its input
    train_loader, val_loader, test_loader = get_dataloaders(cfg.data, category)
    # -------------------

    # Model init passes the whole cfg because it might need model params
    model = ConvAutoencoder(cfg).to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay
    )
    criterion = nn.MSELoss()

    mlflow.set_experiment(cfg.training.project_name)

    with mlflow.start_run(run_name=f"{category}_AE"):
        mlflow.log_param("category", category)
        # Log structured params
        mlflow.log_params(cfg.model.autoencoder)
        mlflow.log_params(cfg.training)

        best_val_loss = float('inf')

        for epoch in range(cfg.training.num_epochs):
            model.train()
            total_loss = 0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg.training.num_epochs}", leave=False)

            for batch in pbar:
                img = batch['image'].to(device)

                recon = model(img)
                loss = criterion(recon, img)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                pbar.set_postfix({'loss': loss.item()})

            # Validation
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch in val_loader:
                    img = batch['image'].to(device)
                    recon = model(img)
                    val_loss += criterion(recon, img).item()

            avg_train_loss = total_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)

            mlflow.log_metric("train_loss", avg_train_loss, step=epoch)
            mlflow.log_metric("val_loss", avg_val_loss, step=epoch)

            print(f"Epoch {epoch + 1}: Train={avg_train_loss:.4f}, Val={avg_val_loss:.4f}")

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(model.state_dict(), f"best_ae_{category}.pth")

        # Evaluation
        print(f"Running Evaluation for {category}...")
        model.load_state_dict(torch.load(f"best_ae_{category}.pth"))

        results = evaluate_autoencoder(model, test_loader, device)

        mlflow.log_metric("test_image_auroc", results["image_auroc"])
        mlflow.log_metric("test_pixel_auroc", results["pixel_auroc"])
        mlflow.log_figure(results["roc_curve_fig"], "roc_curve.png")

        mlflow.log_artifact(f"best_ae_{category}.pth")
        os.remove(f"best_ae_{category}.pth")

        print(f"{category} Completed. Image AUROC: {results['image_auroc']:.4f}")