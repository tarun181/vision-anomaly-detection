import mlflow
import os
import shutil
from mlflow.tracking import MlflowClient


def export_model_artifact(category="bottle", dest_folder="model_artifacts"):
    # 1. Setup
    client = MlflowClient()
    experiment_name = "MVTec_Anomaly_Detection_System"

    # Get Experiment ID
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        print(f"❌ Experiment '{experiment_name}' not found!")
        return

    # 2. Search for the specific run
    # We look for runs named like 'bottle_PatchCore'
    query = f"tags.mlflow.runName = '{category}_PatchCore'"
    runs = client.search_runs(experiment.experiment_id, filter_string=query)

    if not runs:
        print(f"❌ No run found for '{category}_PatchCore'. Did you train it?")
        return

    # Get the most recent run
    best_run = runs[0]
    run_id = best_run.info.run_id
    print(f"✅ Found Run ID: {run_id}")

    # 3. Locate the Artifact
    # MLflow stores artifacts locally in mlruns/<exp_id>/<run_id>/artifacts
    artifact_path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="memory_bank.pt")

    if not os.path.exists(artifact_path):
        print("❌ memory_bank.pt not found in this run's artifacts.")
        return

    # 4. Copy to Destination
    os.makedirs(dest_folder, exist_ok=True)
    dest_path = os.path.join(dest_folder, "memory_bank.pt")

    shutil.copy2(artifact_path, dest_path)
    print(f"🎉 Success! Model copied to:\n   >> {dest_path}")


if __name__ == "__main__":
    # Change "bottle" to whatever category you want to deploy
    export_model_artifact(category="bottle")