
import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

test_path = "datasets/classification_dataset/test"

# Load test dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    test_path,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

# Load trained model
model = tf.keras.models.load_model(
    "models/bird_drone_resnet50.keras"
)

# Evaluate model
loss, accuracy = model.evaluate(test_ds)

print("\nTest Loss:", loss)
print("Test Accuracy:", accuracy * 100, "%")

# Predictions
y_true = np.concatenate([
    labels.numpy().flatten() for images, labels in test_ds
])

y_pred_prob = model.predict(test_ds)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()

# Classification report
print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=["Bird", "Drone"]
))

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))
