def score_scene(image, boxes):

    score = 0

    if len(boxes) >= 2:
        score += 1

    if len(boxes) >= 4:
        score += 1

    return score