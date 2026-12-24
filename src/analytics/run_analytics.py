
from src.tracking.vehicle_tracker import VehicleTracker
from src.counting.vehicle_counter import VehicleCounter
from src.parking.parking_detector import ParkingDetector
from src.entry_exit.entry_exit_detector import EntryExitDetector
from src.analytics.traffic_analytics import TrafficAnalytics
from src.detection.dataset_loader import get_frame_path
from src.database.db_manager import DatabaseManager

import cv2


def run_analytics(
    sequence_id="MVI_20011",
    total_frames=300
):

    # 1. Initialize all modules.
    tracker = VehicleTracker()

    counter = VehicleCounter(line_y=300)

    parking_detector = ParkingDetector(
        roi=(200, 200, 800, 500),
        stationary_threshold=5,
        fps=25
    )

    entry_exit_detector = EntryExitDetector(
        boundary_y=300
    )

    analytics = TrafficAnalytics()

    # 2. Initialize database and create a session.
    db = DatabaseManager()

    session_id = db.create_session(sequence_id)

    print("Database session created:", session_id)

    # Store unique vehicle tracking IDs.
    unique_track_ids = set()

    processed_frames = 0

    # 3. Process video frames.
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

        # Vehicle detection and tracking.
        tracked_vehicles = tracker.track_frame(frame)

        # Save frame-level vehicle detections.
        db.save_detections(
            session_id,
            frame_number,
            tracked_vehicles
        )

        # Store unique tracking IDs.
        for vehicle in tracked_vehicles:
            unique_track_ids.add(vehicle["track_id"])

        # 4. Vehicle counting.
        new_crossings = counter.update(
            tracked_vehicles
        )

        # 5. Parking detection.
        newly_parked = parking_detector.update(
            tracked_vehicles,
            frame_number
        )

        # 6. Entry and exit detection.
        new_events = entry_exit_detector.update(
            tracked_vehicles,
            frame_number
        )

        # 7. Save entry and exit events.
        for event in new_events:

            db.save_event(
                session_id,
                event
            )

        # 8. Save line-crossing events.
        for vehicle in new_crossings:

            db.save_event(
                session_id,
                {
                    "track_id": vehicle["track_id"],
                    "vehicle_type": vehicle["vehicle_type"],
                    "event": "line_crossing",
                    "frame_number": frame_number
                }
            )

        # 9. Save newly parked events.
        for vehicle in newly_parked:

            db.save_event(
                session_id,
                {
                    "track_id": vehicle["track_id"],
                    "vehicle_type": vehicle["vehicle_type"],
                    "event": "parked",
                    "frame_number": frame_number
                }
            )

        processed_frames += 1

        # Display processing progress.
        if frame_number % 25 == 0:

            print(
                f"Frame: {frame_number} | "
                f"Detected IDs: {len(unique_track_ids)} | "
                f"Crossings: {counter.total_count} | "
                f"Currently Parked: "
                f"{parking_detector.get_parked_count()} | "
                f"Inside: "
                f"{len(entry_exit_detector.vehicles_inside)}"
            )

    # 10. Generate final analytics report.
    report = analytics.generate_report(
        unique_track_ids,
        counter,
        parking_detector,
        entry_exit_detector
    )

    print("\nVIDEO PROCESSING SUMMARY")
    print("========================")
    print("Sequence:", sequence_id)
    print("Frames processed:", processed_frames)

    analytics.display_report(report)

    # 11. Save final analytics report.
    db.save_summary(
        session_id,
        report
    )

    # 12. Mark session as completed.
    db.finish_session(
        session_id,
        processed_frames
    )

    print("\nDatabase records saved successfully!")
    print("Completed session ID:", session_id)


if __name__ == "__main__":

    run_analytics(
        sequence_id="MVI_20011",
        total_frames=300
    )
