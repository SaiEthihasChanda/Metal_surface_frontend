import streamlit as st
import requests
import io
import sys
import zipfile
import os
import warnings
from PIL import Image
from ultralytics import YOLO
import tempfile

# Suppress warnings
# warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from requests.packages import urllib3
    urllib3.disable_warnings()
except ImportError:
    pass

st.set_page_config(page_title="Metal Surface Defect Detection", layout="wide")

st.markdown(
    """
    <style>
    .centered-title {
        text-align: center;
        color: blue;  /* Set text color to blue */
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown('<h1 class="centered-title">Metal Surface Defect Detection</h1>', unsafe_allow_html=True)
st.markdown("Upload an image or a folder to detect defects on metal surfaces using machine learning.")

url = 'http://127.0.0.1:5000/Metal_surface_pred'
test_url = 'http://127.0.0.1:5000/'

def zip_folder_in_memory(folder_path):
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        for root, _, files in os.walk(folder_path):
            for file in files:
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, start=folder_path)
                zip_file.write(file_path, arcname)
    zip_buffer.seek(0)
    return zip_buffer

def handle_model_selection(model):
    """Function to handle dropdown selection"""
    st.session_state.selected_model = model
    st.write(f"Selected model: {model}")

st.subheader("Upload Images")
uploaded_image = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

# Dropdown box for model selection
model_options = ["Model 1: YOLOv8n", "Model 2: DSL-YOLO", "Model 3: Custom YOLOv8"]
selected_model = st.selectbox("Select Detection Model", model_options, on_change=handle_model_selection, args=(st.session_state.get('selected_model', model_options[0]),))

with st.container():
    col1, col2, col3 = st.columns([1, 2, 1])
    with col1:
        analyze_button = st.button("Analyze Image")

with st.container():
    col1, col2, col3 = st.columns([1, 2, 1]) 
    if uploaded_image is not None and analyze_button:
        with st.spinner("Analyzing..."):
            if selected_model == "Model 1: YOLOv8n":
                try:
                    # Load pretrained YOLOv8n model
                    model = YOLO("best_neu.pt")
                    
                    # Save uploaded image to temporary file
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
                        img = Image.open(uploaded_image)
                        img.save(tmp_file.name)
                        tmp_file_path = tmp_file.name
                    
                    # Run inference
                    results = model(tmp_file_path)
                    
                    # Save the first result image (YOLO saves annotated image)
                    output_path = tempfile.mktemp(suffix=".jpg")
                    results[0].save(output_path)
                    
                    # Read the processed image for display
                    processed_image = Image.open(output_path)
                    
                    with col1:
                        st.success("Local YOLOv8n processing successful!")
                    
                    # Clean up temporary files
                    os.unlink(tmp_file_path)
                    os.unlink(output_path)
                    
                except Exception as e:
                    with col1:
                        print(f"Local YOLOv8n processing failed: {str(e)}")
            else:
                # API call for DSL-YOLO or Custom YOLOv8
                files = {'image': uploaded_image}
                response = requests.post(url, files=files)
                
                if response.status_code == 200:
                    with col1:
                        st.success("Request successful!")
                    processed_image = Image.open(io.BytesIO(response.content))
                else:
                    with col1:
                        st.error(f"Request failed with status code {response.status_code}")
                    processed_image = None

if uploaded_image is not None:
    with st.container():
        col1, col2, col3 = st.columns([2, 1, 2]) 
        with col1:
            st.image(uploaded_image, caption="Uploaded Image", width=800, use_container_width=True)
        
        if analyze_button and (('processed_image' in locals() and processed_image is not None) or (selected_model == "Model 1: YOLOv8n" and 'processed_image' in locals())):
            with col3:
                st.image(processed_image, caption="Processed Image", width=800, use_container_width=True)

st.markdown("---")
st.markdown("Made by Sai Ethihas Chanda | currently hosted at http://127.0.0.1:5000")