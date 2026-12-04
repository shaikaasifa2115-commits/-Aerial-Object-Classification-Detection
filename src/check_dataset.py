import os

dataset_path = "datasets/classification_dataset"

for split in ["train", "valid", "test"]:
    print("\n", split.upper())

    for category in os.listdir(os.path.join(dataset_path, split)):
        path = os.path.join(dataset_path, split, category)

        if os.path.isdir(path):
            print(category, ":", len(os.listdir(path)), "images")