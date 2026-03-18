from pipeline.object_selector import select_best_objects
from pipeline.anomaly_duplicate import duplicate_object


def generate_anomaly(image, boxes):

    candidates = select_best_objects(image, boxes)[:2]

    for box in candidates:

        result, reveal = duplicate_object(image, box, boxes)

        if result is not None:
            return result, reveal, box  # ✅ RETURN ORIGINAL BOX

    return None, None, None
