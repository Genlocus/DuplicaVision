import random
import cv2
import numpy as np

def histogram_similarity(patch1, patch2):

    patch1 = cv2.resize(patch1, (64,64))
    patch2 = cv2.resize(patch2, (64,64))

    hsv1 = cv2.cvtColor(patch1, cv2.COLOR_BGR2HSV)
    hsv2 = cv2.cvtColor(patch2, cv2.COLOR_BGR2HSV)

    hist1 = cv2.calcHist([hsv1],[0,1],None,[50,60],[0,180,0,256])
    hist2 = cv2.calcHist([hsv2],[0,1],None,[50,60],[0,180,0,256])

    cv2.normalize(hist1, hist1)
    cv2.normalize(hist2, hist2)

    similarity = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)

    return similarity

def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_w = max(0, xB - xA)
    inter_h = max(0, yB - yA)

    inter_area = inter_w * inter_h

    if inter_area == 0:
        return 0.0

    boxA_area = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    boxB_area = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])

    return inter_area / float(boxA_area + boxB_area - inter_area)

def distance(boxA, boxB):

    ax = (boxA[0] + boxA[2]) / 2
    ay = (boxA[1] + boxA[3]) / 2

    bx = (boxB[0] + boxB[2]) / 2
    by = (boxB[1] + boxB[3]) / 2

    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def find_valid_position(image, w, h, original_box, boxes):

    img_h, img_w = image.shape[:2]

    for _ in range(200):
        margin = min(100, img_w // 4, img_h // 4)

        # ensure valid range
        max_x = img_w - w - margin
        max_y = img_h - h - margin

        if max_x <= margin or max_y <= margin:
            return None  # image too small → skip

        x = random.randint(margin, max_x)
        y = random.randint(margin, max_y)

        # prevent placement in top sky area
        if y < img_h * 0.30:
            continue

        new_box = (x, y, x + w, y + h)

        # avoid edges (VERY IMPORTANT)
        nx1, ny1, nx2, ny2 = new_box

        if nx1 < margin or ny1 < margin:
            continue

        if nx2 > img_w - margin or ny2 > img_h - margin:
            continue

        patch = image[y:y+h, x:x+w]

        if patch.shape[0] == 0 or patch.shape[1] == 0:
            continue

        density = edge_density(patch)

        # stronger filter
        if density < 0.02:
            continue

        # ADD THIS (NEW)
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        texture = cv2.Laplacian(gray, cv2.CV_64F).var()

        if texture < 20:
            continue

        d = distance(new_box, original_box)

        # too close → obvious
        if d < w * 2:
            continue

        # too far → unrealistic
        if d > w * 8:
            continue

        x1,y1,x2,y2 = original_box[:4]

        pad = 10

        bg_x1 = max(0, x1-pad)
        bg_y1 = max(0, y1-pad)
        bg_x2 = min(img_w, x2+pad)
        bg_y2 = min(img_h, y2+pad)

        original_patch = image[bg_y1:bg_y2, bg_x1:bg_x2]

        similarity = histogram_similarity(patch, original_patch)

        if similarity < 0.6:
            continue

        collision = False
        for other in boxes:
            if other == original_box:
                continue
            if compute_iou(new_box, other) > 0.15:
                collision = True
                break

        if collision:
            continue

        return new_box

    return None

def edge_density(patch):

    if patch.size == 0:
        return 0

    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)

    edges = cv2.Canny(gray, 50, 150)

    edge_pixels = np.sum(edges > 0)

    total_pixels = patch.shape[0] * patch.shape[1]

    return edge_pixels / float(total_pixels)