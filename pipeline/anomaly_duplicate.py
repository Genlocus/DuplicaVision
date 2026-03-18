import cv2
import numpy as np
import traceback

from pipeline.placement_engine import find_valid_position
from pipeline.sam_segmenter import segment_object
from pipeline.inpainting import inpaint


def create_shadow(mask, offset=(12, 12), blur=25, darkness=0.55):

    # binary mask
    shadow = (mask > 0).astype(np.float32)

    # shift shadow slightly
    M = np.float32([[1, 0, offset[0]], [0, 1, offset[1]]])
    shadow = cv2.warpAffine(shadow, M, (shadow.shape[1], shadow.shape[0]))

    # blur to create soft shadow
    shadow = cv2.GaussianBlur(shadow, (blur, blur), 0)

    shadow = shadow * darkness

    return shadow


def duplicate_object(image, box, boxes):

    x1, y1, x2, y2 = box[:4]

    print("IMAGE SHAPE:", image.shape)
    print("INPUT BOX:", x1, y1, x2, y2)
    # -----------------------------
    # 1. SEGMENT OBJECT WITH SAM
    # -----------------------------
    mask = segment_object(image, box)

    if mask is None:
        return None, None

    obj = image[y1:y2, x1:x2].copy()
    mask_crop = mask[y1:y2, x1:x2]

    if obj.size == 0:
        return None, None

    h, w = obj.shape[:2]

    # -----------------------------
    # 2. REMOVE ORIGINAL OBJECT
    # -----------------------------
    clean_background = inpaint(image.copy(), mask)

    # -----------------------------
    # 3. FIND NEW POSITION
    # -----------------------------
    new_box = find_valid_position(clean_background, w, h, box, boxes)

    if new_box is None:
        return None, None

    nx1, ny1, nx2, ny2 = new_box
    print("PLACEMENT BOX:", nx1, ny1, nx2, ny2)

    result = clean_background.copy()

    # -----------------------------
    # 4. PREPARE MASK
    # -----------------------------
    mask_crop = (mask_crop > 0).astype(np.uint8) * 255
    mask_crop = cv2.GaussianBlur(mask_crop, (5, 5), 0)

    # -----------------------------
    # 5. ADD SYNTHETIC SHADOW
    # -----------------------------
    shadow = create_shadow(mask_crop)

    roi = result[ny1:ny2, nx1:nx2].astype(np.float32)

    for c in range(3):
        roi[:, :, c] = roi[:, :, c] * (1 - shadow)

    result[ny1:ny2, nx1:nx2] = roi.astype(np.uint8)

    # -----------------------------
    # 6. SEAMLESS CLONE
    # -----------------------------
    center = (nx1 + w // 2, ny1 + h // 2)

    try:
        result = cv2.seamlessClone(
            obj,
            result,
            mask_crop,
            center,
            cv2.NORMAL_CLONE
        )
    except cv2.error as e:
        print("seamlessClone OpenCV error:", e)
        traceback.print_exc()
        return None, None

    except Exception as e:
        print("Unexpected error in duplicate_object:", e)
        traceback.print_exc()
        return None, None

    # DEBUG: draw where we THINK the object is
    cv2.rectangle(result, (nx1, ny1), (nx2, ny2), (0, 0, 255), 2)

    # check if clone actually changed pixels
    before = clean_background[ny1:ny2, nx1:nx2]
    after = result[ny1:ny2, nx1:nx2]

    if np.mean(np.abs(after.astype(float) - before.astype(float))) < 2:
        print("❌ CLONE NOT VISIBLE")
        return None, None
    # -----------------------------
    # 7. RESTORE ORIGINAL OBJECT
    # -----------------------------
    original_roi = image[y1:y2, x1:x2]

    original_mask = (mask[y1:y2, x1:x2] > 0)

    result[y1:y2, x1:x2][original_mask] = original_roi[original_mask]
    print("TRUE NEW BOX:", new_box)
    return result, new_box