import mlflow
from mlflow.tracking import MlflowClient
import pandas as pd


def get_results():
    # Connect to local MLflow
    client = MlflowClient()
    experiment = client.get_experiment_by_name("MVTec_Anomaly_Detection_System")

    if experiment is None:
        print("Experiment not found!")
        return

    # Fetch all runs
    runs = client.search_runs(experiment.experiment_id)

    data = []
    for run in runs:
        # We only want the PatchCore runs for now
        if "PatchCore" in run.info.run_name:
            metrics = run.data.metrics
            data.append({
                "Category": run.data.params.get("category", "Unknown"),
                "Image AUROC": metrics.get("image_auroc", 0.0),
                "Pixel AUROC": metrics.get("pixel_auroc", 0.0)
            })

    # Create DataFrame and Sort
    df = pd.DataFrame(data)
    df = df.sort_values("Category")

    print("\n========= PATCHCORE RESULTS =========")
    print(df.to_string(index=False))
    print("=====================================")
    print(f"Mean Image AUROC: {df['Image AUROC'].mean():.4f}")
    print(f"Mean Pixel AUROC: {df['Pixel AUROC'].mean():.4f}")


if __name__ == "__main__":
    get_results()