import os
import random
import cv2
from pipeline.config import DATASET_DIR

image_files = [
    os.path.join(DATASET_DIR, f)
    for f in os.listdir(DATASET_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

random.shuffle(image_files)

index = 0


def load_random_image():

    global index

    if index >= len(image_files):
        index = 0
        random.shuffle(image_files)

    path = image_files[index]
    index += 1

    image = cv2.imread(path)

    if image is None:
        return load_random_image()

    return image, path