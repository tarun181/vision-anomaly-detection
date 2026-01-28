from pydantic import BaseModel

class DetectionResponse(BaseModel):
    filename: str
    anomaly_score: float
    is_anomaly: bool
    heatmap_base64: str
    message: str