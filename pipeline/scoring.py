import math


def box_area(box):

    x1, y1, x2, y2 = box[:4]

    return (x2 - x1) * (y2 - y1)


def score_puzzle(image, reveal_box):

    if reveal_box is None:
        return 0

    h, w = image.shape[:2]

    area = box_area(reveal_box)

    img_area = w * h

    area_ratio = area / img_area

    score = 0

    if 0.01 < area_ratio < 0.2:
        score += 1

    cx = (reveal_box[0] + reveal_box[2]) / 2
    cy = (reveal_box[1] + reveal_box[3]) / 2

    center_dist = math.sqrt((cx - w/2)**2 + (cy - h/2)**2)

    if center_dist < w * 0.4:
        score += 1

    return score