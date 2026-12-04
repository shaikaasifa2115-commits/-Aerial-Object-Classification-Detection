
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

cm = np.array([
    [121, 0],
    [2, 92]
])

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Bird", "Drone"],
    yticklabels=["Bird", "Drone"]
)

plt.title("ResNet50 - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()
plt.savefig("models/resnet50_confusion_matrix.png")
plt.show()
