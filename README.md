# DuplicaVision

DuplicaVision is an automated computer vision pipeline for generating visual puzzle videos based on object duplication in real-world images.

The system processes large-scale image datasets (e.g., Unsplash Lite) and applies a multi-stage pipeline combining object detection, segmentation, and image manipulation to create "find the anomaly" style puzzles.

## ⚙️ Core Pipeline

1. Object Detection (YOLO)
   - Identifies candidate objects within real-world scenes

2. Object Selection
   - Filters and ranks objects based on heuristics (size, position, frequency)

3. Segmentation (SAM)
   - Extracts precise object masks for manipulation

4. Object Duplication & Placement
   - Duplicates selected objects and attempts to place them naturally within the scene using heuristic-based positioning

5. Blending & Rendering
   - Uses OpenCV (seamless cloning, shadow simulation) to integrate the duplicated object

6. Puzzle Scoring
   - Applies rule-based scoring to filter usable outputs

7. Video Generation
   - Generates short-form puzzle videos with zoom and reveal effects

## 🎯 Goal

To automatically generate high volumes of visual puzzle content suitable for short-form platforms like TikTok.

## ⚠️ Limitations

Due to the complexity of real-world scenes, the system struggles with:

- Realistic object placement (lighting, perspective, occlusion)
- Consistent visual quality
- High rejection rate (>95% unusable outputs)

The project serves as an experimental pipeline exploring the limits of classical CV + segmentation for automated content generation.

## 📦 Tech Stack

- Python
- OpenCV
- YOLO (object detection)
- Segment Anything Model (SAM)
- NumPy

## 🧪 Status

Archived / Experimental

This project represents an early-stage approach and has been superseded by more controlled, generative-based methods.
