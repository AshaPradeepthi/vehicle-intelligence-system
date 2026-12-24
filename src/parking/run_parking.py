
from src.tracking.vehicle_tracker import VehicleTracker
from src.parking.parking_detector import ParkingDetector
from src.detection.dataset_loader import get_frame_path

import cv2


def run_parking(
    sequence_id="MVI_20011",
    total_frames=300
):

    tracker = VehicleTracker()

    parking_detector = ParkingDetector(
        roi=(200, 200, 800, 500),
        stationary_threshold=5,
        fps=25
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

        # Detect parked vehicles.
        newly_parked = parking_detector.update(
            tracked_vehicles,
            frame_number
        )

        # Draw parking region.
        x1, y1, x2, y2 = parking_detector.roi

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            2
        )

        cv2.putText(
            frame,
            f"Parked Vehicles: {parking_detector.get_parked_count()}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        # Print newly parked vehicles.
        for vehicle in newly_parked:

            print(
                f"Vehicle parked! "
                f"ID: {vehicle['track_id']}, "
                f"Type: {vehicle['vehicle_type']}, "
                f"Stationary: "
                f"{vehicle['stationary_seconds']:.1f}s"
            )

        if frame_number % 25 == 0:

            print(
                f"Processed frame: {frame_number}, "
                f"Parked vehicles: "
                f"{parking_detector.get_parked_count()}"
            )

    # Final summary must be INSIDE run_parking().
    print("\nPARKING SUMMARY")
    print("----------------")

    print(
        "Currently parked vehicles:",
        parking_detector.get_parked_count()
    )

    print(
        "Total vehicles identified as parked:",
        parking_detector.get_ever_parked_count()
    )

    print(
        "Previously parked vehicle IDs:",
        sorted(parking_detector.ever_parked_ids)
    )


if __name__ == "__main__":

    run_parking(
        sequence_id="MVI_20011",
        total_frames=300
    )

