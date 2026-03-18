from pipeline.image_loader import load_random_image
from pipeline.detector import detect_objects
from pipeline.anomaly_engine import generate_anomaly
from pipeline.scene_scorer import score_scene
from pipeline.puzzle_scorer import score_puzzle
from pipeline.utils import is_image_usable

from renderer.render_video import render_video

import os
import uuid
import time
import os, uuid


BASE_DIR = os.path.dirname(os.path.dirname(__file__))
VIDEO_DIR = os.path.join(BASE_DIR, "videos")


def generate_batch(batch_size):

    max_puzzles = 10
    fail_count = 0
    max_fails = batch_size * 2

    puzzles = []

    for i in range(batch_size):

        if len(puzzles) >= max_puzzles:
            break

        image, name = load_random_image()

        if not is_image_usable(image):
            fail_count += 1
            continue

        boxes = detect_objects(image)

        if len(boxes) == 0:
            fail_count += 1
            continue

        scene_score = score_scene(image, boxes)

        if scene_score < 1:
            fail_count += 1
            continue

        best_result = None
        best_score = 0

        # 🔁 try multiple times per image
        for _ in range(3):

            puzzle_img, reveal_box, original_box = generate_anomaly(image, boxes)

            if puzzle_img is None or original_box is None:
                continue

            puzzle_score = score_puzzle(puzzle_img, original_box, reveal_box)

            if puzzle_score > best_score:
                best_score = puzzle_score
                best_result = (puzzle_img, reveal_box, puzzle_score)

            if puzzle_score >= 8.5:
                break

        # no valid attempt
        if best_result is None:
            fail_count += 1
            continue

        # filter
        if best_score < 6.5:
            print(f"❌ Skipped best attempt: {best_score:.2f}")
            fail_count += 1
            continue

        print(f"✅ Best puzzle: {best_score:.2f}")

        puzzles.append(best_result)

        # reset fail counter on success
        fail_count = 0

        # prevent endless bad runs
        if fail_count > max_fails:
            print("Too many failed attempts → stopping early")
            break

        # small cooldown → prevents overheating
        time.sleep(0.01)

    return puzzles


def render_best(puzzles, top_k):

    os.makedirs(VIDEO_DIR, exist_ok=True)

    if len(puzzles) == 0:
        print("No puzzles to render")
        return

    puzzles_sorted = sorted(puzzles, key=lambda x: x[2], reverse=True)
    best_puzzles = puzzles_sorted[:top_k]

    print("Rendering top puzzles:", len(best_puzzles))

    for puzzle_img, reveal_box, score in best_puzzles:

        filename = f"puzzle_{uuid.uuid4().hex[:8]}.mp4"
        output_path = os.path.join(VIDEO_DIR, filename)

        print(f"Rendering {filename} | score={score:.2f}")



        filename = f"puzzle_{uuid.uuid4().hex[:8]}.mp4"
        output = os.path.join("videos", filename)

        print("USING REVEAL BOX:", reveal_box)
        render_video(puzzle_img, reveal_box, output)

        print("Generated video:", output)

    print("Rendering finished")