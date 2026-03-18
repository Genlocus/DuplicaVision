import torch
import numpy as np
import cv2

from segment_anything import sam_model_registry, SamPredictor

MODEL_PATH = "models/sam_vit_b.pth"

device = "cuda" if torch.cuda.is_available() else "cpu"

sam = sam_model_registry["vit_b"](checkpoint=MODEL_PATH)
sam.to(device)

predictor = SamPredictor(sam)


def segment_object(image, box):

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    predictor.set_image(image_rgb)

    x1, y1, x2, y2 = box[:4]

    input_box = np.array([x1,y1,x2,y2])

    masks, scores, _ = predictor.predict(
        box=input_box[None,:],
        multimask_output=True
    )

    best_mask = masks[np.argmax(scores)]

    return best_mask.astype(np.uint8)