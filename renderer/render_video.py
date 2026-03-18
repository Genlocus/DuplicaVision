import cv2
import numpy as np

from .animations import apply_zoom
from .draw_text import draw_hook
from .draw_timer import draw_timer
from .reveal import draw_reveal
from .layout import prepare_frame


FPS = 30
PUZZLE_TIME = 7
REVEAL_TIME = 2

def transform_bbox(bbox, scale, x_offset, y_offset):
    x1, y1, x2, y2 = bbox

    # scale
    x1 = x1 * scale
    x2 = x2 * scale
    y1 = y1 * scale
    y2 = y2 * scale

    # ✅ FIX: ADD offsets (not subtract)
    x1 += x_offset
    x2 += x_offset
    y1 += y_offset
    y2 += y_offset

    return [int(x1), int(y1), int(x2), int(y2)]

def is_bbox_visible(bbox, width, height):

    x1, y1, x2, y2 = bbox

    if x2 < 0 or x1 > width:
        return False

    if y2 < 0 or y1 > height:
        return False

    return True

def render_video(image, bbox, output):

    frame, scale, x_offset, y_offset = prepare_frame(image)

    # ✅ FIRST define width/height
    height, width = frame.shape[:2]

    # ✅ THEN transform bbox
    bbox = transform_bbox(bbox, scale, x_offset, y_offset)

    print("AFTER TRANSFORM:", bbox)

    # ✅ THEN clamp
    x1, y1, x2, y2 = bbox

    x1 = max(0, min(width - 1, x1))
    x2 = max(0, min(width - 1, x2))
    y1 = max(0, min(height - 1, y1))
    y2 = max(0, min(height - 1, y2))

    bbox = [x1, y1, x2, y2]

    # ✅ THEN visibility check
    if not is_bbox_visible(bbox, width, height):
        print("❌ BBOX OUTSIDE FRAME → SKIP")
        return

    height, width = frame.shape[:2]

    total_frames = FPS * (PUZZLE_TIME + REVEAL_TIME)

    writer = cv2.VideoWriter(
        output,
        cv2.VideoWriter_fourcc(*'mp4v'),
        FPS,
        (width, height)
    )

    for i in range(total_frames):
        frame_copy = frame.copy()

        # ONLY zoom during puzzle phase
        current_bbox = bbox.copy()

        seconds = PUZZLE_TIME - int(i / FPS)

        draw_hook(frame_copy, "Find the duplicate")

        if i < FPS * PUZZLE_TIME:

            draw_timer(frame_copy, max(seconds, 0))

        else:
            # ✅ USE current_bbox (NOT bbox)
            draw_reveal(frame_copy, current_bbox, i)

            cv2.rectangle(
                frame_copy,
                (current_bbox[0], current_bbox[1]),
                (current_bbox[2], current_bbox[3]),
                (0, 255, 0),  # green
                2
            )


        writer.write(frame_copy)

    writer.release()