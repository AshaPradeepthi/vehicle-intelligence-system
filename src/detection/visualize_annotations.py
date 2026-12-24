
import cv2
from pathlib import Path

from src.detection.dataset_loader import (
    iter_annotations,
    find_annotation,
    get_frame_path,
)


def visualize_ground_truth(sequence_id: str, frame_number: int):

    # Load the corresponding image
    image_path = get_frame_path(sequence_id, frame_number)
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    # Read XML annotations
    xml_path = find_annotation(sequence_id)

    annotations = iter_annotations(xml_path)

    count = 0

    for annotation in annotations:

        if annotation["frame_number"] != frame_number:
            continue

        x1 = int(annotation["x1"])
        y1 = int(annotation["y1"])
        x2 = int(annotation["x2"])
        y2 = int(annotation["y2"])

        vehicle_type = annotation["vehicle_type"]
        track_id = annotation["track_id"]

        # Draw bounding box
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Draw category and tracking ID
        label = f"{vehicle_type} | ID: {track_id}"

        cv2.putText(
            image,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

        count += 1

    # Save visualization
    output_dir = Path("outputs/visualizations")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir /
        f"ground_truth_{sequence_id}_frame_{frame_number:05d}.jpg"
    )

    cv2.imwrite(str(output_path), image)

    print(f"Sequence: {sequence_id}")
    print(f"Frame: {frame_number}")
    print(f"Vehicles annotated: {count}")
    print(f"Visualization saved: {output_path}")


if __name__ == "__main__":

    visualize_ground_truth(
        sequence_id="MVI_20011",
        frame_number=1
    )
