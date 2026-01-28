from fastapi import FastAPI, UploadFile, File, HTTPException
from contextlib import asynccontextmanager
from PIL import Image
import io
import torch
from omegaconf import OmegaConf

from src.inference.predict import AnomalyDetector
from src.preprocessing.transforms import get_transforms
from src.api.schemas import DetectionResponse

# Global State
detector = None
transforms = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load Model
    global detector, transforms

    # Load Config
    # We construct a synthetic config to match what PatchCore expects
    conf = OmegaConf.load("configs/service.yaml")

    # Merge with a dummy structure to satisfy PatchCore class requirements if needed
    # (Assuming PatchCore class uses cfg.model.patchcore...)
    full_conf = OmegaConf.create({
        "model": {"patchcore": conf.model},
        "training": {"device": "cpu"}
    })

    # Initialize Logic
    detector = AnomalyDetector(full_conf)
    detector.load_model()

    # Get Transforms (We reuse the function from training, but need to mock cfg)
    train_tf, test_tf, mask_tf = get_transforms(
        OmegaConf.create({
            "pixel_stats": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
            "image_size": conf.model.input_size
        })
    )
    transforms = test_tf

    print("✅ System Ready for Inference")
    yield
    # Shutdown logic (if any)
    print("🛑 System Shutting Down")


app = FastAPI(title="Visual Anomaly Detection API", lifespan=lifespan)


@app.get("/health")
def health_check():
    return {"status": "healthy", "model": "PatchCore"}


@app.post("/detect", response_model=DetectionResponse)
async def detect_anomaly(file: UploadFile = File(...)):
    global detector

    # 1. Validate Image
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(status_code=400, detail="Invalid file type. Use JPEG or PNG.")

    try:
        # 2. Read & Preprocess
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        # Transform [3, 224, 224] -> Add Batch Dim -> [1, 3, 224, 224]
        input_tensor = transforms(image).unsqueeze(0)

        # 3. Inference
        result = detector.predict(input_tensor)

        return {
            "filename": file.filename,
            "anomaly_score": result["anomaly_score"],
            "is_anomaly": result["is_anomaly"],
            "heatmap_base64": result["heatmap_base64"],
            "message": "Defect detected" if result["is_anomaly"] else "Normal component"
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))