
from src.tracking.vehicle_tracker import VehicleTracker
from src.counting.vehicle_counter import VehicleCounter
from src.detection.dataset_loader import get_frame_path

import cv2


def run_counting(
    sequence_id="MVI_20011",
    total_frames=300
):

    tracker = VehicleTracker()

    counter = VehicleCounter(line_y=300)

    for frame_number in range(1, total_frames + 1):

        image_path = get_frame_path(
            sequence_id,
            frame_number
        )

        if not image_path.exists():
            continue

        frame = cv2.imread(str(image_path))

        if frame is None:
            continue

        # Track vehicles in the current frame.
        tracked_vehicles = tracker.track_frame(frame)

        # Update vehicle counts.
        new_crossings = counter.update(
            tracked_vehicles
        )

        # Draw the virtual counting line.
        cv2.line(
            frame,
            (0, counter.line_y),
            (frame.shape[1], counter.line_y),
            (0, 0, 255),
            2
        )

        # Display total count.
        cv2.putText(
            frame,
            f"Total Count: {counter.total_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )

        # Highlight newly counted vehicles.
        for vehicle in new_crossings:

            print(
                f"Vehicle crossed! "
                f"ID: {vehicle['track_id']}, "
                f"Type: {vehicle['vehicle_type']}"
            )

        if frame_number % 25 == 0:

            print(
                f"Processed frame: {frame_number}, "
                f"Total count: {counter.total_count}"
            )

    print("\nVEHICLE COUNTING SUMMARY")
    print("------------------------")

    summary = counter.get_summary()

    print("Total vehicles counted:", summary["total_count"])
    print("Category counts:", summary["category_counts"])
    print("Counted IDs:", summary["counted_ids"])


if __name__ == "__main__":

    run_counting(
        sequence_id="MVI_20011",
        total_frames=300
    )
