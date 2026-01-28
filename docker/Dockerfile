# Use slim python image to save space
FROM python:3.10-slim

# Install system dependencies (OpenCV/GL required for some image libs)
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first to leverage Docker cache
COPY requirements_inference.txt .
RUN pip install --no-cache-dir -r requirements_inference.txt

# Copy source code and configs
COPY src/ src/
COPY configs/ configs/
COPY model_artifacts/ model_artifacts/

# Expose port (Render sets $PORT env var, but we document 10000)
EXPOSE 10000

# Start command
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "10000"]