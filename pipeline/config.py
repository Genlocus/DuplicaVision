import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset/test")
VIDEO_DIR = os.path.join(BASE_DIR, "output/videos")

IMAGE_SIZE = (1080, 1920)

YOLO_MODEL = "yolov8n.pt"

COUNTDOWN_SECONDS = 8

BATCH_SIZE = 23
KEEP_TOP_K = 15