import cv2
import numpy as np


def draw_reveal(frame, bbox, frame_index):

    x1, y1, x2, y2 = bbox

    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    base_radius = max(x2 - x1, y2 - y1)

    pulse = 1 + 0.25 * np.sin(frame_index * 0.3)

    radius = int(base_radius * pulse)

    cv2.circle(frame, (cx, cy), radius, (0, 255, 255), 8)