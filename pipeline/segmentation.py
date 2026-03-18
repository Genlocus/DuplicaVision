from ultralytics import YOLO
import torch
import numpy as np

# load FastSAM segmentation model
model = YOLO("FastSAM-s.pt")

device = "cuda" if torch.cuda.is_available() else "cpu"


def segment_object(image, box):

    results = model(image, device=device)[0]

    if results.masks is None:
        return None

    masks = results.masks.data.cpu().numpy()

    x1, y1, x2, y2 = box[:4]

    best_mask = None
    best_overlap = 0

    for mask in masks:

        mask = mask.astype(np.uint8)

        overlap = mask[y1:y2, x1:x2].sum()

        if overlap > best_overlap:
            best_overlap = overlap
            best_mask = mask

    if best_mask is None:
        return None

    return best_mask * 255