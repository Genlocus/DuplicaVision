import torch
import cv2
import numpy as np

model = torch.jit.load("models/big-lama.pt").cuda().eval()


def pad_to_modulo(img, mod=8):

    h, w = img.shape[:2]

    new_h = (h + mod - 1) // mod * mod
    new_w = (w + mod - 1) // mod * mod

    pad_h = new_h - h
    pad_w = new_w - w

    img = cv2.copyMakeBorder(
        img,
        0,
        pad_h,
        0,
        pad_w,
        cv2.BORDER_REFLECT
    )

    return img, h, w


def inpaint(image, mask):

    img = image.copy()

    if len(mask.shape) == 3:
        mask = mask[:, :, 0]

    mask = (mask > 0).astype(np.float32)

    # PAD IMAGE AND MASK FOR LAMA
    img, orig_h, orig_w = pad_to_modulo(img)
    mask, _, _ = pad_to_modulo(mask)

    img = img.astype(np.float32) / 255.0

    img = torch.from_numpy(img).permute(2,0,1).unsqueeze(0).cuda()
    mask = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).cuda()

    with torch.no_grad():
        output = model(img, mask)

    output = output[0].permute(1,2,0).cpu().numpy()

    output = (output * 255).astype(np.uint8)

    # REMOVE PADDING
    output = output[:orig_h, :orig_w]

    return output
