import cv2
import numpy as np

def prepare_frame(img):

    target_w = 1080
    target_h = 1920

    h, w = img.shape[:2]

    scale = min(target_w / w, target_h / h)

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(img, (new_w, new_h))

    # create black canvas
    frame = np.zeros((target_h, target_w, 3), dtype=np.uint8)

    # center image
    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2

    frame[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

    return frame, scale, x_offset, y_offset