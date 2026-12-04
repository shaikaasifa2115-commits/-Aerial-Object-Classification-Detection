import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

# Load trained model
model = tf.keras.models.load_model("models/bird_drone_cnn.keras")

# Load test dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    "datasets/classification_dataset/test",
    image_size=(128, 128),
    batch_size=32,
    label_mode="binary",
    shuffle=False
)

# Normalize images
normalization = tf.keras.layers.Rescaling(1./255)

test_ds = test_ds.map(lambda x, y: (normalization(x), y))

# Evaluate model
loss, accuracy = model.evaluate(test_ds)

print("\nTest Accuracy:", accuracy * 100, "%")
print("Test Loss:", loss)

# Get actual and predicted labels
y_true = np.concatenate([
    y.numpy().flatten() for x, y in test_ds
])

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