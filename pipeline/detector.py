from ultralytics import YOLO
from pipeline.config import YOLO_MODEL

model = YOLO(YOLO_MODEL)


# classes that are useless for puzzles
BAD_CLASSES = {
    "potted plant",
    "person",
    "dog",
    "cat",
    "bird",
    "tv",
    "bed",
    "couch",
}

# objects that make GOOD puzzles
PREFERRED_CLASSES = {
    "cup",
    "bottle",
    "book",
    "bowl",
    "apple",
    "banana",
    "fork",
    "spoon",
    "knife",
    "cell phone",
    "remote",
    "clock",
    "mouse"
}


def detect_objects(image):

    results = model(image)[0]

    preferred_boxes = []
    other_boxes = []

    for i, box in enumerate(results.boxes.xyxy):

        x1, y1, x2, y2 = box.tolist()

        img_h, img_w = image.shape[:2]
        img_area = img_w * img_h

        w = x2 - x1
        h = y2 - y1

        box_area = w * h
        area_ratio = box_area / img_area

        # remove tiny objects
        if w < 60 or h < 60:
            continue

        # remove very large objects
        if area_ratio > 0.18:
            continue

        cls = int(results.boxes.cls[i])
        name = model.names[cls]

        if name in BAD_CLASSES:
            continue

        box_tuple = (int(x1), int(y1), int(x2), int(y2), name)

        # prefer puzzle-friendly objects
        if name in PREFERRED_CLASSES:
            preferred_boxes.append(box_tuple)
        else:
            other_boxes.append(box_tuple)

    # if preferred objects exist, use them
    if preferred_boxes:
        return preferred_boxes

    # otherwise fallback to other objects
    # combine but keep preferred first
    return preferred_boxes + other_boxes
