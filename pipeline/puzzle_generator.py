from pipeline.image_loader import load_random_image
from pipeline.detector import detect_objects
from pipeline.object_selector import select_best_object
from pipeline.anomaly_engine import generate_anomaly
from renderer.render_video import render_video
from pipeline.scoring import score_puzzle


def generate_puzzle():

    image, name = load_random_image()

    boxes = detect_objects(image)

    if not boxes:
        return

    best_box = select_best_object(image, boxes)

    if best_box is None:
        return

    puzzle_img, reveal_box = generate_anomaly(image, [best_box])

    score = score_puzzle(puzzle_img, reveal_box)

    if score < 1:
        return

    import os, uuid

    filename = f"puzzle_{uuid.uuid4().hex[:8]}.mp4"
    output = os.path.join("videos", filename)

    render_video(puzzle_img, reveal_box, output)

    print("Generated video:", output)