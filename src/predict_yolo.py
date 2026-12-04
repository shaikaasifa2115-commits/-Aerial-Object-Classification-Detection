from ultralytics import YOLO

# Load trained YOLO model
model = YOLO("models/best.pt")

# Test image
image_path = "sample_images/drone_test.jpg"

# Perform object detection
results = model.predict(
    source=image_path,
    conf=0.25,
    save=True
)

# Display detected objects
for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        print(
            f"Detected: {model.names[class_id]} "
            f"| Confidence: {confidence:.2%}"
        )

print("Detection completed!")