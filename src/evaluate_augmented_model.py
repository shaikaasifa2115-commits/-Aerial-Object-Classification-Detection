
import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

IMG_SIZE = (128, 128)
BATCH_SIZE = 32

# Load test dataset
test_path = "datasets/classification_dataset/test"

test_ds = tf.keras.utils.image_dataset_from_directory(
    test_path,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

# Load augmented CNN model
model = tf.keras.models.load_model(
    "models/bird_drone_cnn_aug.keras"
)

# Evaluate model
loss, accuracy = model.evaluate(test_ds)

print("\nTest Accuracy:", accuracy * 100, "%")
print("Test Loss:", loss)

# Get actual labels
y_true = np.concatenate([
    labels.numpy().flatten() for images, labels in test_ds
])

# Get predictions
predictions = model.predict(test_ds)
y_pred = (predictions > 0.5).astype(int).flatten()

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