import cv2


def draw_hook(frame, text):

    font = cv2.FONT_HERSHEY_DUPLEX
    scale = 2.8

    thickness = 3

    (w, h), _ = cv2.getTextSize(text, font, scale, thickness)

    x = (frame.shape[1] - w) // 2
    y = 220

    cv2.putText(frame, text, (x, y),
                font, scale, (0, 0, 0), 8, cv2.LINE_AA)

    cv2.putText(frame, text, (x, y),
                font, scale, (255, 255, 255), thickness, cv2.LINE_AA)