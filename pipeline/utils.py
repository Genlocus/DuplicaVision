import numpy as np
import cv2

def is_image_usable(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # blur check
    if cv2.Laplacian(gray, cv2.CV_64F).var() < 50:
        return False

    # edge density
    edges = cv2.Canny(gray, 100, 200)
    density = np.mean(edges > 0)

    if density < 0.02:
        return False

    return True
