
import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from ultralytics import YOLO
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Aerial Vision AI",
    page_icon="🚀",
    layout="wide"
)

# --------------------------------------------------
# MODEL PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

CLASSIFICATION_MODEL_PATH = BASE_DIR / "models" / "bird_drone_resnet50.keras"
DETECTION_MODEL_PATH = BASE_DIR / "models" / "best.pt"


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

@st.cache_resource
def load_classification_model():
    return tf.keras.models.load_model(CLASSIFICATION_MODEL_PATH)


@st.cache_resource
def load_detection_model():
    return YOLO(str(DETECTION_MODEL_PATH))


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.main-title {
    background: linear-gradient(120deg, #14213d, #2855a6);
    padding: 35px;
    border-radius: 15px;
    color: white;
    margin-bottom: 30px;
}

.main-title h1 {
    color: white;
    font-size: 40px;
}

.main-title p {
    color: #e8efff;
    font-size: 17px;
}

.metric-card {
    background-color: #ffffff;
    border: 1px solid #dce3f0;
    border-radius: 14px;
    padding: 22px;
    text-align: center;
}

.metric-value {
    font-size: 28px;
    font-weight: bold;
    color: #2855a6;
}

.metric-label {
    color: #64748b;
    font-size: 15px;
}

.footer {
    text-align: center;
    color: gray;
    padding: 20px;
    margin-top: 40px;
    border-top: 1px solid #dddddd;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.title("🚀 Aerial Vision AI")

    st.divider()

    st.subheader("Navigation")

    page = st.radio(
        "Select Page",
        [
            "Dashboard",
            "Image Classification",
            "Object Detection",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("Bird and Drone Intelligence System")
    st.caption("Deep Learning | Computer Vision")


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.markdown("""
    <div class="main-title">
        <h1>🚀 Aerial Vision AI</h1>
        <p>Intelligent Aerial Object Classification and Detection using Deep Learning</p>
        <p>Identify birds and drones from aerial images using ResNet50 and YOLOv8.</p>
    </div>
    """, unsafe_allow_html=True)

    st.header("Project Overview")

    st.write(
        "This system uses deep learning and computer vision "
        "to classify aerial images and detect objects with bounding boxes."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">99.07%</div>
            <div class="metric-label">ResNet50 Test Accuracy</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">81.76%</div>
            <div class="metric-label">YOLOv8 Test mAP@50</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">2</div>
            <div class="metric-label">Object Classes</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.header("Available Features")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🧠 Image Classification")

        st.write(
            "Classify an uploaded image as Bird or Drone "
            "using the trained ResNet50 model."
        )

    with col2:
        st.subheader("🎯 Object Detection")

        st.write(
            "Detect birds and drones using YOLOv8 "
            "and visualize their bounding boxes."
        )

    st.info("Select a feature from the sidebar to get started.")


# --------------------------------------------------
# IMAGE CLASSIFICATION
# --------------------------------------------------

elif page == "Image Classification":

    st.title("🧠 Image Classification")

    st.write(
        "Upload an aerial image to classify it as Bird or Drone "
        "using the trained ResNet50 model."
    )

    uploaded_file = st.file_uploader(
        "Upload an Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

        if st.button("Analyse Image", type="primary"):

            with st.spinner("Analysing image..."):

                try:
                    model = load_classification_model()

                    resized_image = image.resize((224, 224))

                    image_array = np.array(
                        resized_image,
                        dtype=np.float32
                    )

                    image_array = np.expand_dims(
                        image_array,
                        axis=0
                    )

                    prediction = model.predict(
                        image_array,
                        verbose=0
                    )[0][0]

                    if prediction >= 0.5:
                        predicted_class = "Drone"
                        confidence = float(prediction)
                    else:
                        predicted_class = "Bird"
                        confidence = 1 - float(prediction)

                    st.success("Classification Completed!")

                    st.subheader("Prediction")
                    st.title(predicted_class)

                    st.subheader("Confidence")
                    st.title(f"{confidence * 100:.2f}%")

                except Exception as e:
                    st.error(f"Classification error: {e}")


# --------------------------------------------------
# OBJECT DETECTION
# --------------------------------------------------

elif page == "Object Detection":

    st.title("🎯 Object Detection")

    st.write(
        "Upload an aerial image to detect birds and drones "
        "using the trained YOLOv8 model."
    )

    uploaded_file = st.file_uploader(
        "Upload an Image",
        type=["jpg", "jpeg", "png"],
        key="detection_uploader"
    )

    confidence_threshold = st.slider(
        "Detection Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

        if st.button("Analyse Image", type="primary"):

            with st.spinner("Detecting objects..."):

                try:
                    model = load_detection_model()

                    results = model.predict(
                        source=image,
                        conf=confidence_threshold,
                        imgsz=416,
                        verbose=False
                    )

                    result = results[0]

                    st.success("Object Detection Completed!")

                    # Display image with bounding boxes
                    detected_image = result.plot()

                    # Convert BGR to RGB
                    detected_image = detected_image[:, :, ::-1]

                    st.subheader("Detection Results")

                    st.image(
                        detected_image,
                        use_container_width=True
                    )

                    st.subheader("Detected Objects")

                    if result.boxes is not None and len(result.boxes) > 0:

                        for box in result.boxes:

                            class_id = int(box.cls[0])
                            confidence = float(box.conf[0])

                            class_name = model.names[class_id]

                            st.write(
                                f"**{class_name}** — "
                                f"Confidence: {confidence * 100:.2f}%"
                            )

                    else:
                        st.warning("No objects detected in this image.")

                except Exception as e:
                    st.error(f"Detection error: {e}")


# --------------------------------------------------
# ABOUT PROJECT
# --------------------------------------------------

elif page == "About Project":

    st.title("📘 About the Project")

    st.header("Aerial Object Classification & Detection")

    st.write(
        "This project implements a deep learning-based system "
        "to identify birds and drones in aerial images."
    )

    # Models
    st.header("Models Used")

    st.markdown("""
    **1. ResNet50**

    - Transfer learning architecture.
    - Used for binary image classification.
    - Predicts Bird or Drone.

    **2. YOLOv8n**

    - Object detection architecture.
    - Identifies objects and their locations.
    - Displays bounding boxes and confidence scores.
    """)

    # Dataset classes
    st.header("Dataset Classes")

    st.markdown("""
    - Bird
    - Drone
    """)

    # Dataset details
    st.header("Dataset Details")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Classification Images", "3,319")

    with col2:
        st.metric("Object Detection Images", "3,493")

    st.subheader("Classification Dataset")

    st.markdown("""
    - Training: 2,662 images
    - Validation: 442 images
    - Testing: 215 images
    """)

    st.subheader("Object Detection Dataset")

    st.markdown("""
    - Training: 2,728 images
    - Validation: 448 images
    - Testing: 317 images
    """)

    st.info(
        "Note: The YOLO test evaluation covered 224 images, "
        "although the dataset folder count was 317 images."
    )

    # Technologies
    st.header("Technologies Used")

    st.markdown("""
    - Python
    - TensorFlow and Keras
    - PyTorch
    - Ultralytics YOLOv8
    - Streamlit
    - NumPy
    - Pillow
    """)

    # Model performance
    st.header("Model Performance")

    performance_data = {
        "Model": [
            "CNN",
            "Augmented CNN",
            "MobileNetV2",
            "ResNet50",
            "YOLOv8n"
        ],
        "Evaluation Metric": [
            "Test Accuracy",
            "Test Accuracy",
            "Test Accuracy",
            "Test Accuracy",
            "Test mAP@50"
        ],
        "Result": [
            "78.14%",
            "78.60%",
            "97.21%",
            "99.07%",
            "81.76%"
        ]
    }

    st.table(performance_data)

    st.subheader("YOLOv8n Test Evaluation")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Precision", "80.20%")
    col2.metric("Recall", "80.05%")
    col3.metric("mAP@50", "81.76%")
    col4.metric("mAP@50–95", "52.72%")

    # Objective
    st.header("Project Objective")

    st.write(
        "To develop an intelligent computer vision system "
        "capable of distinguishing birds from drones and "
        "detecting their locations in images."
    )

    st.info(
        "The reported metrics are from the project's "
        "existing evaluation results."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    Aerial Vision AI | Bird and Drone Classification & Detection
    <br>
    Deep Learning | Computer Vision
</div>
""", unsafe_allow_html=True)
