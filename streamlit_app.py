import streamlit as st
import requests
import base64
from PIL import Image
import io

# --- Config ---
st.set_page_config(page_title="Industrial Anomaly Detection", layout="wide")

# Get API URL from secrets or default to local for testing
# On Render/Streamlit Cloud, set API_URL in environment variables
API_URL = st.secrets.get("API_URL", "http://localhost:10000")

st.title("🏭 Manufacturing Defect Detector")
st.markdown(f"**Backend Status:** Checking connection to `{API_URL}`...")

# --- Sidebar ---
st.sidebar.header("Configuration")
st.sidebar.info("Model: PatchCore (ResNet50)\nCategory: Bottle")
threshold = st.sidebar.slider("Anomaly Threshold", 0.0, 1.0, 0.6)

# --- Main UI ---
uploaded_file = st.file_uploader("Upload Component Image", type=["jpg", "png"])

if uploaded_file is not None:
    # Display Original
    col1, col2 = st.columns(2)

    image = Image.open(uploaded_file)
    with col1:
        st.subheader("Original Image")
        st.image(image, use_column_width=True)

    if st.button("Analyze Component"):
        with st.spinner("Analyzing... (Note: Cold start may take 50s on free tier)"):
            try:
                # Prepare Request
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}

                # Call API
                response = requests.post(f"{API_URL}/detect", files=files)

                if response.status_code == 200:
                    data = response.json()

                    # Process Response
                    score = data["anomaly_score"]
                    is_anomaly = score > threshold  # Override backend decision with slider
                    heatmap_data = base64.b64decode(data["heatmap_base64"])
                    heatmap_img = Image.open(io.BytesIO(heatmap_data))

                    # Display Results
                    with col2:
                        st.subheader("Anomaly Heatmap")
                        st.image(heatmap_img, use_column_width=True)

                    # Metrics
                    st.divider()
                    m1, m2 = st.columns(2)
                    m1.metric("Anomaly Score", f"{score:.4f}")

                    if is_anomaly:
                        m2.error("🚨 DEFECT DETECTED")
                    else:
                        m2.success("✅ NORMAL")

                else:
                    st.error(f"Error {response.status_code}: {response.text}")

            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to Backend. Is it running?")
            except Exception as e:
                st.error(f"An error occurred: {e}")