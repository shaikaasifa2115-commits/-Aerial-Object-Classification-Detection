
import tensorflow as tf
import numpy as np
from PIL import Image

IMG_SIZE = (224, 224)

# Load trained ResNet50 model
model = tf.keras.models.load_model(
    "models/bird_drone_resnet50.keras"
)

def predict_image(image_path):

    img = Image.open(image_path).convert("RGB")
    img = img.resize(IMG_SIZE)

    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)

    # Make prediction
    prediction = model.predict(img_array, verbose=0)[0][0]

    if prediction >= 0.5:
        print("Prediction: Drone")
        print("Confidence:", round(float(prediction) * 100, 2), "%")
    else:
        print("Prediction: Bird")
        print("Confidence:", round((1 - float(prediction)) * 100, 2), "%")


# Test images
predict_image("sample_images/bird_test.jpg")
predict_image("sample_images/drone_test.jpg")
