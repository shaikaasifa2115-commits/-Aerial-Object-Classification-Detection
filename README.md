# Aerial Vision AI – Bird and Drone Classification & Detection

## Live Demo

**Try the application:**  
https://shaikaasifa2115-commits--aerial-object-classification-app-be0itp.streamlit.app/

## Project Overview

Aerial Vision AI is a deep learning-based computer vision application designed to distinguish between birds and drones in aerial images.

The project implements two approaches:

1. **Image Classification:** Classifies an uploaded image as either Bird or Drone using a trained ResNet50 model.
2. **Object Detection:** Detects birds and drones in images using YOLOv8 and displays bounding boxes with confidence scores.

Both functionalities are integrated into a user-friendly Streamlit web application.

## Objectives

- Develop a deep learning model to classify birds and drones.
- Experiment with different CNN architectures and transfer learning.
- Implement object detection using YOLOv8.
- Evaluate and compare model performance.
- Deploy the application using Streamlit Community Cloud.

## Technologies Used

- Python
- TensorFlow and Keras
- PyTorch
- Ultralytics YOLOv8
- Streamlit
- NumPy
- OpenCV
- Pillow
- Google Colab

## Models Implemented

### Image Classification

Four architectures were trained and evaluated:

- CNN
- Augmented CNN
- MobileNetV2
- ResNet50

**Classification Results**

| Model | Test Accuracy |
|---|---:|
| CNN | 78.14% |
| Augmented CNN | 78.60% |
| MobileNetV2 | 97.21% |
| ResNet50 | 99.07% |

ResNet50 achieved the highest classification accuracy of 99.07%, correctly classifying 213 out of 215 test images.

### Object Detection

YOLOv8n was trained to detect two classes:

- Bird
- Drone

**YOLOv8 Evaluation Results**

| Metric | Result |
|---|---:|
| Precision | 80.20% |
| Recall | 80.05% |
| mAP@50 | 81.76% |
| mAP@50–95 | 52.72% |

## Dataset

Two separate datasets were used for classification and object detection.

### Classification Dataset

| Split | Images |
|---|---:|
| Training | 2,662 |
| Validation | 442 |
| Testing | 215 |
| **Total** | **3,319** |

Classes: Bird and Drone.

### Object Detection Dataset

| Split | Images |
|---|---:|
| Training | 2,728 |
| Validation | 448 |
| Testing | 317 |
| **Total** | **3,493** |

The object detection dataset contains images and corresponding annotation files.

Note: The recorded YOLO test evaluation covered 224 images, while the dataset folder contained 317 test images.

## Project Structure

```text
Aerial_Objection_Classification/
│
├── datasets/
│   ├── classification_dataset/
│   └── object_detection_Dataset/
│
├── models/
│   ├── bird_drone_resnet50.keras
│   └── best.pt
│
├── sample_images/
│   ├── bird_test.jpg
│   └── drone_test.jpg
│
├── src/
│   ├── check_dataset.py
│   ├── prepare_dataset.py
│   ├── train_model.py
│   ├── train_model_augmented.py
│   ├── train_mobilenet.py
│   ├── train_resnet50.py
│   ├── train_yolo.py
│   ├── evaluate_model.py
│   ├── evaluate_resnet50.py
│   ├── evaluate_yolo.py
│   ├── predict_image.py
│   └── predict_yolo.py
│
├── app.py
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/shaikaasifa2115-commits/-Aerial-Object-Classification-Detection.git
```

### 2. Navigate to the project directory

```bash
cd -Aerial-Object-Classification-Detection
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

**Note:** The trained model files `bird_drone_resnet50.keras` and `best.pt` must be present inside the `models/` directory. The datasets are not included in the GitHub repository.

## Application Features

- Interactive dashboard.
- Bird and drone image classification.
- Object detection with bounding boxes.
- Confidence score display.
- Model performance and dataset information.

## Deployment

The application is deployed using **Streamlit Community Cloud**.

Live application:  
https://shaikaasifa2115-commits--aerial-object-classification-app-be0itp.streamlit.app/

## Future Scope

- Extend the system to support additional aerial object classes.
- Improve detection accuracy and robustness.
- Integrate real-time video-based detection.
- Explore deployment on edge devices.

## Conclusion

Aerial Vision AI combines image classification and object detection to distinguish birds from drones using deep learning.

The project explores multiple classification architectures, implements YOLOv8 for object detection, and integrates the trained models into a Streamlit application for practical demonstration and testing.
