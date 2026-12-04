
from ultralytics import YOLO

# Load pretrained YOLO model
model = YOLO("yolov8n.pt")

# Train on our bird and drone dataset
results = model.train(
    data="datasets/object_detection_Dataset/data.yaml",
    epochs=15,
    imgsz=416,
    batch=4,
    workers=0,
    device="cpu",
    project="models",
    name="bird_drone_yolo",
    patience=5
)

print("YOLO training completed!")
