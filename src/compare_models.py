
import matplotlib.pyplot as plt

models = [
    "CNN",
    "Augmented CNN",
    "MobileNetV2",
    "ResNet50"
]

accuracies = [
    78.14,
    78.60,
    97.21,
    99.07
]

plt.figure(figsize=(9, 5))

bars = plt.bar(models, accuracies)

plt.title("Bird vs Drone Classification - Model Comparison")
plt.xlabel("Models")
plt.ylabel("Test Accuracy (%)")
plt.ylim(0, 105)

for bar, accuracy in zip(bars, accuracies):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{accuracy:.2f}%",
        ha="center"
    )

plt.tight_layout()
plt.savefig("models/model_comparison.png")
plt.show()
