import streamlit as st
import cv2
import numpy as np
import os
from PIL import Image
from tensorflow.keras.models import load_model
import tempfile
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Vehicle Damage Detection",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        color: #2c3e50;
        font-weight: 500;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    .damaged {
        background-color: #fff5f5;
        border-left: 5px solid #e53e3e;
        color: #2d3748;
    }
    .damaged h2, .damaged h3, .damaged p {
        color: #2d3748;
    }
    .undamaged {
        background-color: #f0fff4;
        border-left: 5px solid #38a169;
        color: #2d3748;
    }
    .undamaged h2, .undamaged h3, .undamaged p {
        color: #2d3748;
    }
    .stProgress > div > div > div > div {
        background-color: #1f77b4;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_damage_model():
    """Load the vehicle damage detection model"""
    model_paths = [
        'models/vehicle_damage_model.h5',
        '../models/vehicle_damage_model.h5',
        'vehicle_damage_model.h5'
    ]
    
    for path in model_paths:
        if os.path.exists(path):
            try:
                model = load_model(path)
                return model, path
            except Exception as e:
                st.error(f"Error loading model from {path}: {e}")
                continue
    
    return None, None

def preprocess_image(image):
    """Preprocess image for prediction"""
    # Convert PIL to numpy array
    img_array = np.array(image)
    
    # Convert RGB to BGR if needed (OpenCV format)
    if len(img_array.shape) == 3 and img_array.shape[2] == 3:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    # Resize to 224x224
    img_resized = cv2.resize(img_array, (224, 224))
    
    # Convert to RGB
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    
    # Normalize
    img_normalized = img_rgb.astype('float32') / 255.0
    
    # Add batch dimension
    img_batch = np.expand_dims(img_normalized, axis=0)
    
    return img_batch, img_rgb

def predict_image(model, image):
    """Predict damage on a single image"""
    img_batch, img_processed = preprocess_image(image)
    
    # Make prediction
    prediction = model.predict(img_batch, verbose=0)[0][0]
    
    # Interpret result
    if prediction > 0.5:
        result = "UNDAMAGED"
        confidence = prediction * 100
    else:
        result = "DAMAGED"
        confidence = (1 - prediction) * 100
    
    return result, confidence, prediction, img_processed

def main():
    # Header
    st.markdown('<h1 class="main-header">🚗 Vehicle Damage Detection</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load model
    with st.spinner("Loading model..."):
        model, model_path = load_damage_model()
    
    if model is None:
        st.error("❌ Model not found! Please ensure the model file exists in the models/ directory.")
        st.info("💡 Train the model first using: `python src/train.py`")
        return
    
    st.success(f"✅ Model loaded successfully from: {model_path}")
    
    # Sidebar
    with st.sidebar:
        st.header("📋 Instructions")
        st.markdown("""
        1. **Single Image**: Upload one image to get instant prediction
        2. **Batch Processing**: Upload multiple images at once
        3. **Drag & Drop**: Simply drag images into the upload area
        4. **Supported Formats**: JPG, JPEG, PNG, BMP
        """)
        
        st.markdown("---")
        st.header("ℹ️ About")
        st.markdown("""
        This app uses a deep learning model to detect 
        vehicle damage from images.
        
        **Model**: VGG16 Transfer Learning
        **Input Size**: 224x224 pixels
        """)
    
    # Main content
    tab1, tab2 = st.tabs(["📸 Single Image", "📁 Batch Processing"])
    
    # Tab 1: Single Image
    with tab1:
        st.subheader("Upload a single vehicle image")
        
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=['jpg', 'jpeg', 'png', 'bmp'],
            help="Drag and drop an image here, or click to browse"
        )
        
        if uploaded_file is not None:
            # Display image
            image = Image.open(uploaded_file)
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.image(image, caption="Uploaded Image", use_container_width=True)
            
            with col2:
                # Make prediction
                with st.spinner("Analyzing image..."):
                    result, confidence, raw_score, processed_img = predict_image(model, image)
                
                # Display result
                result_class = "damaged" if result == "DAMAGED" else "undamaged"
                result_emoji = "🔴" if result == "DAMAGED" else "🟢"
                
                st.markdown(f"""
                <div class="prediction-box {result_class}">
                    <h2>{result_emoji} {result}</h2>
                    <h3>Confidence: {confidence:.2f}%</h3>
                    <p>Raw Score: {raw_score:.4f}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Progress bar
                st.progress(confidence / 100)
                
                # Additional info
                st.markdown("---")
                st.markdown(f"**File Name**: {uploaded_file.name}")
                st.markdown(f"**Image Size**: {image.size[0]} x {image.size[1]} pixels")
    
    # Tab 2: Batch Processing
    with tab2:
        st.subheader("Upload multiple images for batch processing")
        
        uploaded_files = st.file_uploader(
            "Choose multiple images...",
            type=['jpg', 'jpeg', 'png', 'bmp'],
            accept_multiple_files=True,
            help="Drag and drop multiple images here, or click to browse"
        )
        
        if uploaded_files:
            st.info(f"📊 {len(uploaded_files)} image(s) uploaded")
            
            if st.button("🚀 Process All Images", type="primary"):
                results = []
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for idx, uploaded_file in enumerate(uploaded_files):
                    status_text.text(f"Processing {idx + 1}/{len(uploaded_files)}: {uploaded_file.name}")
                    
                    try:
                        image = Image.open(uploaded_file)
                        result, confidence, raw_score, _ = predict_image(model, image)
                        results.append({
                            'filename': uploaded_file.name,
                            'result': result,
                            'confidence': confidence,
                            'raw_score': raw_score,
                            'image': image
                        })
                    except Exception as e:
                        st.error(f"Error processing {uploaded_file.name}: {e}")
                    
                    progress_bar.progress((idx + 1) / len(uploaded_files))
                
                status_text.text("✅ Processing complete!")
                
                # Display results
                st.markdown("---")
                st.subheader("📊 Results Summary")
                
                damaged_count = sum(1 for r in results if r['result'] == "DAMAGED")
                undamaged_count = sum(1 for r in results if r['result'] == "UNDAMAGED")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("🔴 Damaged", damaged_count)
                with col2:
                    st.metric("🟢 Undamaged", undamaged_count)
                
                # Detailed results
                st.markdown("---")
                st.subheader("📋 Detailed Results")
                
                # Create grid layout for results
                num_cols = 3
                for i in range(0, len(results), num_cols):
                    cols = st.columns(num_cols)
                    for j, col in enumerate(cols):
                        if i + j < len(results):
                            r = results[i + j]
                            with col:
                                st.image(r['image'], caption=r['filename'], use_container_width=True)
                                
                                result_class = "damaged" if r['result'] == "DAMAGED" else "undamaged"
                                result_emoji = "🔴" if r['result'] == "DAMAGED" else "🟢"
                                
                                st.markdown(f"""
                                <div class="prediction-box {result_class}">
                                    <strong>{result_emoji} {r['result']}</strong><br>
                                    Confidence: {r['confidence']:.2f}%
                                </div>
                                """, unsafe_allow_html=True)
                
                # Download results as text
                st.markdown("---")
                results_text = "Filename\tResult\tConfidence\n"
                for r in results:
                    results_text += f"{r['filename']}\t{r['result']}\t{r['confidence']:.2f}%\n"
                
                st.download_button(
                    label="📥 Download Results (CSV)",
                    data=results_text,
                    file_name="damage_detection_results.csv",
                    mime="text/csv"
                )

if __name__ == "__main__":
    main()

