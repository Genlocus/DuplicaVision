import cv2
import numpy as np

def get_patch(img, box):
    x1, y1, x2, y2 = box[:4]
    patch = img[y1:y2, x1:x2]
    if patch.size == 0:
        return None
    return cv2.resize(patch, (64, 64))

def realism_score(image, original_box, duplicate_box):

    p_orig = get_patch(image, original_box)
    p_dup = get_patch(image, duplicate_box)

    if p_orig is None or p_dup is None:
        return 0

    # --- 1. brightness match ---
    b1 = np.mean(p_orig)
    b2 = np.mean(p_dup)

    brightness_diff = abs(b1 - b2)

    brightness_score = max(0, 1 - brightness_diff / 50)

    # --- 2. edge consistency ---
    e1 = cv2.Canny(p_orig, 100, 200)
    e2 = cv2.Canny(p_dup, 100, 200)

    edge_diff = abs(np.mean(e1) - np.mean(e2))

    edge_score = max(0, 1 - edge_diff / 50)

    # --- 3. color similarity ---
    color_diff = np.mean(np.abs(p_orig.astype(float) - p_dup.astype(float)))

    color_score = max(0, 1 - color_diff / 50)

    # combine
    return (brightness_score + edge_score + color_score) / 3

def edge_density(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    return np.mean(edges > 0)


def color_variance(image):
    return np.var(image)


def bbox_area_ratio(box, image):
    x1, y1, x2, y2 = box[:4]
    area = (x2 - x1) * (y2 - y1)
    total = image.shape[0] * image.shape[1]
    return area / total


def distance_score(box1, box2):
    cx1 = (box1[0] + box1[2]) / 2
    cy1 = (box1[1] + box1[3]) / 2

    cx2 = (box2[0] + box2[2]) / 2
    cy2 = (box2[1] + box2[3]) / 2

    dist = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)

    # normalize by image diagonal (~1000 px typical)
    return min(dist / 500, 1.0)


def histogram_similarity(img, box1, box2):
    def get_patch(img, box):
        x1, y1, x2, y2 = box[:4]
        patch = img[y1:y2, x1:x2]
        if patch.size == 0:
            return None
        return cv2.resize(patch, (64, 64))

    p1 = get_patch(img, box1)
    p2 = get_patch(img, box2)

    if p1 is None or p2 is None:
        return 0

    h1 = cv2.calcHist([p1], [0,1,2], None, [8,8,8], [0,256]*3)
    h2 = cv2.calcHist([p2], [0,1,2], None, [8,8,8], [0,256]*3)

    h1 = cv2.normalize(h1, h1).flatten()
    h2 = cv2.normalize(h2, h2).flatten()

    return cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL)


def score_puzzle(image, original_box, duplicate_box):

    score = 0

    # -----------------------------
    # 1. Scene quality (0–3)
    # -----------------------------
    ed = edge_density(image)
    cv = color_variance(image)

    if ed > 0.05:
        score += 1
    if ed > 0.10:
        score += 1
    if cv > 500:
        score += 1

    # -----------------------------
    # 2. Object size (0–2)
    # -----------------------------
    area = bbox_area_ratio(duplicate_box, image)

    if 0.01 < area < 0.08:
        score += 2
    elif 0.005 < area < 0.12:
        score += 1

    # -----------------------------
    # 3. Distance (0–2)
    # -----------------------------
    d = distance_score(original_box, duplicate_box)

    if d > 0.5:
        score += 2
    elif d > 0.25:
        score += 1

    # -----------------------------
    # 4. Visual similarity (0–2)
    # -----------------------------
    sim = histogram_similarity(image, original_box, duplicate_box)

    if sim > 0.7:
        score += 2
    elif sim > 0.5:
        score += 1

    # -----------------------------
    # FINAL: 0–9 scale → normalize to 10
    # -----------------------------
    # --- realism ---
    r = realism_score(image, original_box, duplicate_box)

    # add weight
    final_score = (score / 9) * 8 + r * 2

    return final_score