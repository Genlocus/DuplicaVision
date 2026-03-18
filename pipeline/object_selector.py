import math


def box_area(box):

    x1, y1, x2, y2 = box[:4]
    return (x2 - x1) * (y2 - y1)


def box_center(box):

    x1, y1, x2, y2 = box[:4]

    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    return cx, cy


def distance(box1, box2):

    cx1, cy1 = box_center(box1)
    cx2, cy2 = box_center(box2)

    return math.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)


def score_object(image, box, boxes):

    h, w = image.shape[:2]

    area = box_area(box)
    img_area = w * h

    area_ratio = area / img_area

    score = 0

    # size scoring
    if 0.01 < area_ratio < 0.15:
        score += 1

    # center distance scoring
    cx, cy = box_center(box)

    center_dist = math.sqrt((cx - w/2)**2 + (cy - h/2)**2)

    if center_dist < w * 0.45:
        score += 1

    # isolation scoring
    min_dist = float("inf")

    for other in boxes:

        if other == box:
            continue

        d = distance(box, other)

        if d < min_dist:
            min_dist = d

    if min_dist > 80:
        score += 1

    return score


from collections import Counter


GOOD_CLASSES = [
    "cup", "bottle", "book", "bowl", "vase"
]


def select_best_objects(image, boxes, max_candidates=5):

    if not boxes:
        return []

    # -----------------------------
    # 1. COUNT CLASSES
    # -----------------------------
    class_counts = Counter([b[4] for b in boxes])

    # -----------------------------
    # 2. FILTER VALID OBJECTS
    # -----------------------------
    valid_boxes = []

    for box in boxes:
        cls = box[4]

        # ❌ only allow good classes
        if cls not in GOOD_CLASSES:
            continue

        # ❌ must appear multiple times
        if class_counts[cls] < 3:
            continue

        valid_boxes.append(box)

    # ❌ no valid objects → no puzzle
    if len(valid_boxes) == 0:
        return []

    # -----------------------------
    # 3. SCORE ONLY VALID OBJECTS
    # -----------------------------
    scored = []

    for box in valid_boxes:
        score = score_object(image, box, valid_boxes)
        scored.append((score, box))

    scored.sort(reverse=True, key=lambda x: x[0])

    candidates = [b for _, b in scored[:max_candidates]]

    return candidates
