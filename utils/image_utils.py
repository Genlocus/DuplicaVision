import cv2


def crop_vertical(image):

    h, w = image.shape[:2]

    target_ratio = 9 / 16

    current_ratio = w / h

    if current_ratio > target_ratio:

        new_w = int(h * target_ratio)
        x1 = (w - new_w) // 2
        x2 = x1 + new_w

        cropped = image[:, x1:x2]

    else:

        new_h = int(w / target_ratio)
        y1 = (h - new_h) // 2
        y2 = y1 + new_h

        cropped = image[y1:y2, :]

    cropped = cv2.resize(cropped, (1080, 1920))

    return cropped