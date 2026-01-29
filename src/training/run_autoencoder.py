import torch
import torch.nn as nn
import torch.optim as optim
import mlflow
import yaml
import os
from pathlib import Path
from tqdm import tqdm
from src.ingestion.data_loader import get_dataloaders
from src.models.autoencoder import ConvAutoencoder
from src.utils.common import get_categories


PROJECT_ROOT = Path(__file__).resolve().parents[2]

def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


# Load all configurations manually into dictionaries
data_cfg = load_yaml(PROJECT_ROOT / "configs" / "data.yaml")
model_cfg = load_yaml(PROJECT_ROOT / "configs" / "model.yaml")["autoencoder"]
train_cfg = load_yaml(PROJECT_ROOT / "configs" / "training.yaml")


def train():
    # 1. Setup Device & Reproducibility
    torch.manual_seed(train_cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # 2. Prepare Data
    # This uses the config inside data_loader.py, but relies on the categories set in data.yaml
    train_loader, val_loader, test_loader = get_dataloaders()

    # 3. Initialize Model
    # We pass the dictionary; ensure your Autoencoder class accepts it or doesn't crash
    model = ConvAutoencoder(model_cfg).to(device)

    # 4. Optimizer & Loss
    optimizer = optim.Adam(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"]
    )
    criterion = nn.MSELoss()

    # 5. MLflow Experiment Setup
    mlflow.set_tracking_uri(train_cfg.get("save_dir", "./mlruns"))
    mlflow.set_experiment(train_cfg["project_name"])

    # Determine Run Name
    cats = data_cfg["categories"]
    if cats == "all":
        run_name = "Unified_All_Categories"
    else:
        run_name = f"Unified_{len(cats)}_Categories"

    print(f"Starting Training Run: {run_name}")

    with mlflow.start_run(run_name=run_name):
        # Log Hyperparameters
        mlflow.log_params(train_cfg)
        mlflow.log_params(model_cfg)
        mlflow.log_param("categories", str(cats))

        best_val_loss = float('inf')

        # --- Training Loop ---
        for epoch in range(train_cfg["num_epochs"]):
            model.train()
            total_train_loss = 0

            # Progress Bar
            pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{train_cfg['num_epochs']}")

            for batch in pbar:
                # Move data to device
                images = batch["image"].to(device)

                # Forward Pass
                outputs = model(images)
                loss = criterion(outputs, images)

                # Backward Pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_train_loss += loss.item()
                pbar.set_postfix({'loss': loss.item()})

            avg_train_loss = total_train_loss / len(train_loader)

            # --- Validation Loop ---
            model.eval()
            total_val_loss = 0
            with torch.no_grad():
                for batch in val_loader:
                    images = batch["image"].to(device)
                    outputs = model(images)
                    loss = criterion(outputs, images)
                    total_val_loss += loss.item()

            avg_val_loss = total_val_loss / len(val_loader)

            # Log Metrics
            mlflow.log_metric("train_loss", avg_train_loss, step=epoch)
            mlflow.log_metric("val_loss", avg_val_loss, step=epoch)

            print(f"Epoch {epoch + 1} | Train Loss: {avg_train_loss:.5f} | Val Loss: {avg_val_loss:.5f}")

            # Save Best Model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                model_path = "best_autoencoder.pth"
                torch.save(model.state_dict(), model_path)
                print(f"   --> New Best Model Saved (Val Loss: {best_val_loss:.5f})")

        # End of Training
        print("Training Complete.")

        # Log the final model artifact to MLflow
        mlflow.log_artifact("best_autoencoder.pth")

        # Optional: Clean up local file
        if os.path.exists("best_autoencoder.pth"):
            os.remove("best_autoencoder.pth")


if __name__ == "__main__":
    train()