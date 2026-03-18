import cv2


def draw_timer(frame, seconds):

    font = cv2.FONT_HERSHEY_DUPLEX

    # TIMER
    timer_text = f"{seconds}"

    scale = 2.2
    thickness = 4

    (w, h), _ = cv2.getTextSize(timer_text, font, scale, thickness)

    x = (frame.shape[1] - w) // 2
    y = 1780

    # black outline
    cv2.putText(frame, timer_text, (x, y),
                font, scale, (0,0,0), 8, cv2.LINE_AA)

    # white text
    cv2.putText(frame, timer_text, (x, y),
                font, scale, (255,255,255), thickness, cv2.LINE_AA)


    # CALL TO ACTION TEXT
    cta = "Comment when you see it"

    scale_cta = 1.4
    thickness_cta = 2

    (w2, h2), _ = cv2.getTextSize(cta, font, scale_cta, thickness_cta)

    x2 = (frame.shape[1] - w2) // 2
    y2 = 1860

    cv2.putText(frame, cta, (x2, y2),
                font, scale_cta, (0,0,0), 5, cv2.LINE_AA)

    cv2.putText(frame, cta, (x2, y2),
                font, scale_cta, (255,255,255), thickness_cta, cv2.LINE_AA)