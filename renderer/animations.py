import cv2


def apply_zoom(frame, zoom_factor):

    zoom_factor = min(zoom_factor, 1.03)

    h, w = frame.shape[:2]

    new_w = int(w * zoom_factor)
    new_h = int(h * zoom_factor)

    resized = cv2.resize(frame, (new_w, new_h))

    x = max(0, (new_w - w) // 2)
    y = max(0, (new_h - h) // 2)

    cropped = resized[y:y+h, x:x+w]

    # ✅ SAFETY CHECK
    if cropped.shape[0] != h or cropped.shape[1] != w:
        return frame  # fallback

    return cropped