
from ultralytics import YOLO
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load trained YOLO model
model = YOLO("models/best.pt")

# Evaluate on the test dataset
metrics = model.val(
    data="datasets/object_detection_Dataset/data.yaml",
    split="test",
    imgsz=416,
    batch=4,
    device="cpu",
    plots=True
)

# Extract evaluation metrics
results = metrics.results_dict

precision = results["metrics/precision(B)"]
recall = results["metrics/recall(B)"]
map50 = results["metrics/mAP50(B)"]
map5095 = results["metrics/mAP50-95(B)"]

# Display results
print("\nYOLOv8n Test Evaluation")
print("-----------------------")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"mAP@50:    {map50:.4f}")
print(f"mAP@50-95: {map5095:.4f}")

# Save metrics to a text file
output_dir = Path("models")
output_dir.mkdir(exist_ok=True)

with open(output_dir / "yolo_evaluation.txt", "w") as file:
    file.write("YOLOv8n Test Evaluation\n")
    file.write("-----------------------\n")
    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall: {recall:.4f}\n")
    file.write(f"mAP@50: {map50:.4f}\n")
    file.write(f"mAP@50-95: {map5095:.4f}\n")

print("\nEvaluation results saved successfully!")
print("Check the runs/detect/val folder for evaluation plots.")
