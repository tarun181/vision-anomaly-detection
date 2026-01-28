import io
import base64
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def generate_heatmap_base64(image_tensor, anomaly_map, alpha=0.4):
    """
    Overlays the anomaly heatmap on the original image and returns a Base64 string.
    """
    # 1. Normalize Anomaly Map to 0-1 for visualization
    am_min, am_max = anomaly_map.min(), anomaly_map.max()
    if am_max == am_min:
        am_norm = anomaly_map
    else:
        am_norm = (anomaly_map - am_min) / (am_max - am_min)

    # 2. Create Heatmap (Jet Colormap)
    cmap = plt.get_cmap("jet")
    heatmap = cmap(am_norm)  # Returns RGBA [H, W, 4]

    # Drop Alpha channel from heatmap to mix manually
    heatmap_rgb = heatmap[..., :3] * 255

    # 3. Denormalize Original Image (Tensor -> Numpy Image)
    # ImageNet stats: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    img_np = image_tensor.permute(1, 2, 0).cpu().numpy()
    img_np = (img_np * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]) * 255
    img_np = np.clip(img_np, 0, 255).astype(np.uint8)

    # 4. Blend
    blended = (heatmap_rgb * alpha + img_np * (1 - alpha)).astype(np.uint8)

    # 5. Convert to Base64
    pil_img = Image.fromarray(blended)
    buff = io.BytesIO()
    pil_img.save(buff, format="JPEG")
    img_str = base64.b64encode(buff.getvalue()).decode("utf-8")

    return img_str