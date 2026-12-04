import matplotlib.pyplot as plt
import os
import random
from PIL import Image

dataset_path = "datasets/classification_dataset/train"

classes = ["bird", "drone"]

plt.figure(figsize=(10, 6))

for i, category in enumerate(classes):
    folder = os.path.join(dataset_path, category)

    images = os.listdir(folder)
    selected = random.sample(images, 3)

    for j, img_name in enumerate(selected):
        img_path = os.path.join(folder, img_name)

        img = Image.open(img_path)

        plt.subplot(2, 3, i * 3 + j + 1)
        plt.imshow(img)
        plt.title(category)
        plt.axis("off")

plt.tight_layout()
plt.show()