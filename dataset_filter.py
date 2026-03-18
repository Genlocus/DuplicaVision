import os
import shutil
import cv2
import numpy as np
import torch
import clip

from PIL import Image
from tqdm import tqdm

INPUT = "unsplash"
OUTPUT = "dataset/unsplash_filtered_new"

os.makedirs(OUTPUT, exist_ok=True)

print("Input folder:", INPUT)
print("Output folder:", OUTPUT)

files = [f for f in os.listdir(INPUT) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
print("Files found:", len(files))


# -----------------------------
# DEVICE
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

model, preprocess = clip.load("ViT-B/32", device=device)


# -----------------------------
# PROMPTS
# -----------------------------
POSITIVE_PROMPTS = [
    "a cluttered desk with many objects",
    "a messy kitchen counter with many items",
    "a table full of objects",
    "a shelf with many products",
    "a workspace with office supplies",
    "a dining table with food",
    "a desk with electronics and tools",
    "a kitchen workspace with ingredients",
    "a supermarket shelf full of products",
    "a table with many small objects",
    "a tabletop with many objects"
]

NEGATIVE_PROMPTS = [
    "a landscape",
    "a mountain landscape",
    "a beach scene",
    "a forest scene",
    "a close up portrait",
    "a single object close up",
    "a minimalistic scene",
    "an empty room",
    "a sky with clouds"
]


# -----------------------------
# TEXT EMBEDDINGS
# -----------------------------
text = clip.tokenize(POSITIVE_PROMPTS + NEGATIVE_PROMPTS).to(device)

with torch.no_grad():
    text_features = model.encode_text(text)
    text_features /= text_features.norm(dim=-1, keepdim=True)

pos_features = text_features[:len(POSITIVE_PROMPTS)]
neg_features = text_features[len(POSITIVE_PROMPTS):]


# -----------------------------
# FILTER LOOP
# -----------------------------
accepted = 0

for file in tqdm(files):

    path = os.path.join(INPUT, file)

    try:
        # -----------------------------
        # LOAD IMAGE
        # -----------------------------
        img = Image.open(path).convert("RGB")

        w, h = img.size

        # ❌ Reject portrait (bad for TikTok puzzles)
        if h > w:
            continue

        # -----------------------------
        # EDGE / TEXTURE FILTER
        # -----------------------------
        img_cv = cv2.imread(path)

        if img_cv is None:
            continue

        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

        edges = cv2.Canny(gray, 100, 200)
        density = np.mean(edges > 0)

        # ❌ too empty OR too chaotic
        if density < 0.02 or density > 0.25:
            continue

        # texture check (important)
        texture = cv2.Laplacian(gray, cv2.CV_64F).var()

        if texture < 25:
            continue

        # -----------------------------
        # CLIP SCORING
        # -----------------------------
        image = preprocess(img).unsqueeze(0).to(device)

        with torch.no_grad():
            image_features = model.encode_image(image)
            image_features /= image_features.norm(dim=-1, keepdim=True)

            pos_score = (image_features @ pos_features.T).max().item()
            neg_score = (image_features @ neg_features.T).max().item()

            score = pos_score - neg_score

        # ✅ STRONGER THRESHOLD
        if score > 0.05:
            shutil.copy(path, os.path.join(OUTPUT, file))
            accepted += 1

    except Exception as e:
        # optional debug:
        # print("Error:", e)
        pass


# -----------------------------
# STATS
# -----------------------------
print("\n✅ Accepted images:", accepted)
print("Acceptance rate:", round(accepted / len(files), 3))