import torch
import torch.nn.functional as F
import faiss
import numpy as np
from scipy.ndimage import gaussian_filter
from src.models.patchcore import PatchCore
from src.inference.heatmap import generate_heatmap_base64


class AnomalyDetector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device("cpu")  # Force CPU for Render Free Tier
        self.model = None
        self.index = None

    def load_model(self):
        print("Loading PatchCore Model...")
        # Initialize Architecture
        self.model = PatchCore(self.cfg)
        self.model.to(self.device)
        self.model.eval()

        # Load Memory Bank Tensor
        print(f"Loading Memory Bank from {self.cfg.model.memory_bank_path}...")
        memory_bank = torch.load(self.cfg.model.memory_bank_path, map_location=self.device)

        # Rebuild FAISS Index (Flat L2)
        d = memory_bank.shape[1]
        self.index = faiss.IndexFlatL2(d)
        self.index.add(memory_bank.numpy())
        print(f"Model Loaded. Index Size: {self.index.ntotal}")

    def predict(self, image_tensor):
        """
        Args:
            image_tensor: [1, 3, 224, 224] Normalized Tensor
        Returns:
            dict with score, prediction, heatmap
        """
        with torch.no_grad():
            # 1. Extract Features
            features = self.model(image_tensor)
            embedding = self.model.embed(features)

            # 2. Nearest Neighbor Search
            B, C, H, W = embedding.shape
            query_vectors = embedding.permute(0, 2, 3, 1).reshape(-1, C).cpu().numpy()
            distances, _ = self.index.search(query_vectors, 1)

            # 3. Reshape & Upsample
            anomaly_map = distances.reshape(B, H, W)
            anomaly_map_t = torch.tensor(anomaly_map).unsqueeze(1)

            anomaly_map_resized = F.interpolate(
                anomaly_map_t, size=(224, 224), mode='bilinear', align_corners=False
            )

            # 4. Smoothing
            am_np = anomaly_map_resized.squeeze().cpu().numpy()
            am_np = gaussian_filter(am_np, sigma=4)

            # 5. Score Calculation
            score = np.max(am_np)

            # 6. Heatmap Generation
            heatmap_b64 = generate_heatmap_base64(image_tensor.squeeze(), am_np)

            return {
                "anomaly_score": float(score),
                "is_anomaly": bool(score > self.cfg.model.anomaly_threshold),
                "heatmap_base64": heatmap_b64
            }