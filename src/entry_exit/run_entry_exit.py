
from src.tracking.vehicle_tracker import VehicleTracker
from src.entry_exit.entry_exit_detector import EntryExitDetector
from src.detection.dataset_loader import get_frame_path

import cv2


def run_entry_exit(
    sequence_id="MVI_20011",
    total_frames=300
):

    tracker = VehicleTracker()

    entry_exit_detector = EntryExitDetector(
        boundary_y=300
    )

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

        # Track vehicles.
        tracked_vehicles = tracker.track_frame(frame)

        # Detect entry and exit events.
        new_events = entry_exit_detector.update(
            tracked_vehicles,
            frame_number
        )

        # Draw virtual boundary.
        cv2.line(
            frame,
            (0, entry_exit_detector.boundary_y),
            (frame.shape[1], entry_exit_detector.boundary_y),
            (0, 0, 255),
            2
        )

        # Display current vehicles inside.
        cv2.putText(
            frame,
            f"Inside: {len(entry_exit_detector.vehicles_inside)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        # Print new events.
        for event in new_events:

            print(
                f"{event['event'].upper()} | "
                f"ID: {event['track_id']} | "
                f"Type: {event['vehicle_type']} | "
                f"Frame: {event['frame_number']}"
            )

        if frame_number % 25 == 0:

            print(
                f"Processed frame: {frame_number}, "
                f"Inside: "
                f"{len(entry_exit_detector.vehicles_inside)}"
            )

    # Final summary.
    summary = entry_exit_detector.get_summary()

    print("\nENTRY / EXIT SUMMARY")
    print("--------------------")

    print("Total entries:", summary["total_entries"])
    print("Total exits:", summary["total_exits"])
    print("Currently inside:", summary["vehicles_inside"])
    print("Vehicle IDs inside:", summary["vehicles_inside_ids"])


if __name__ == "__main__":

    run_entry_exit(
        sequence_id="MVI_20011",
        total_frames=300
    )