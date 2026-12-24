
import argparse
import time
import cv2

from src.tracking.vehicle_tracker import VehicleTracker
from src.counting.vehicle_counter import VehicleCounter
from src.parking.parking_detector import ParkingDetector
from src.entry_exit.entry_exit_detector import EntryExitDetector
from src.analytics.traffic_analytics import TrafficAnalytics
from src.detection.dataset_loader import get_frame_path, list_sequences
from src.database.db_manager import DatabaseManager


def process_sequence(
    sequence_id,
    frame_count,
    max_frames,
    tracker,
    db,
):
    """Process one sequence and save its independent analytics session."""

    tracker.reset_tracker()

    counter = VehicleCounter(line_y=300)

    parking_detector = ParkingDetector(
        roi=(200, 200, 800, 500),
        stationary_threshold=5,
        fps=25,
    )

    entry_exit_detector = EntryExitDetector(boundary_y=300)
    analytics = TrafficAnalytics()

    # Skip a sequence only if its latest session is fully complete.
    previous = db.get_latest_session(sequence_id)

    if (
        previous is not None
        and previous["status"] == "completed"
        and previous["total_frames"] == frame_count
    ):
        print(f"\nSkipping {sequence_id}: already completed.")
        return "skipped"

    # Remove incomplete or outdated results before restarting.
    if previous is not None:
        print(f"\nRestarting {sequence_id}: removing previous incomplete session.")
        db.delete_session(previous["session_id"])

    session_id = db.create_session(sequence_id)

    frames_to_process = (
        min(frame_count, max_frames)
        if max_frames is not None
        else frame_count
    )

    unique_track_ids = set()
    processed_frames = 0
    failed_frames = 0
    sequence_start = time.perf_counter()

    print(f"\nProcessing: {sequence_id}")
    print(f"Available frames: {frame_count}")
    print(f"Frames planned: {frames_to_process}")
    print(f"Database session: {session_id}")

    try:
        for frame_number in range(1, frames_to_process + 1):

            image_path = get_frame_path(sequence_id, frame_number)

            if not image_path.exists():
                failed_frames += 1
                continue

            frame = cv2.imread(str(image_path))

            if frame is None:
                failed_frames += 1
                continue

            tracked_vehicles = tracker.track_frame(frame)

            db.save_detections(
                session_id,
                frame_number,
                tracked_vehicles,
            )

            for vehicle in tracked_vehicles:
                unique_track_ids.add(vehicle["track_id"])

            new_crossings = counter.update(tracked_vehicles)

            newly_parked = parking_detector.update(
                tracked_vehicles,
                frame_number,
            )

            new_events = entry_exit_detector.update(
                tracked_vehicles,
                frame_number,
            )

            for event in new_events:
                db.save_event(session_id, event)

            for vehicle in new_crossings:
                db.save_event(session_id, {
                    "track_id": vehicle["track_id"],
                    "vehicle_type": vehicle["vehicle_type"],
                    "event": "line_crossing",
                    "frame_number": frame_number,
                })

            for vehicle in newly_parked:
                db.save_event(session_id, {
                    "track_id": vehicle["track_id"],
                    "vehicle_type": vehicle["vehicle_type"],
                    "event": "parked",
                    "frame_number": frame_number,
                })

            processed_frames += 1

            if frame_number % 10 == 0:
                elapsed = time.perf_counter() - sequence_start
                fps = processed_frames / elapsed if elapsed > 0 else 0

                print(
                    f"Frame: {frame_number}/{frames_to_process} | "
                    f"Unique IDs: {len(unique_track_ids)} | "
                    f"Crossings: {counter.total_count} | "
                    f"Parked: {parking_detector.get_parked_count()} | "
                    f"Inside: {len(entry_exit_detector.vehicles_inside)} | "
                    f"Speed: {fps:.2f} FPS"
                )

        report = analytics.generate_report(
            unique_track_ids,
            counter,
            parking_detector,
            entry_exit_detector,
        )

        analytics.display_report(report)
        db.save_summary(session_id, report)

        status = (
            "completed"
            if processed_frames == frame_count and failed_frames == 0
            else "partial"
        )

        db.finish_session(
            session_id,
            processed_frames,
            status=status,
        )

        elapsed = time.perf_counter() - sequence_start
        fps = processed_frames / elapsed if elapsed > 0 else 0

        print(f"\nSequence finished: {sequence_id}")
        print(f"Frames processed: {processed_frames}")
        print(f"Frames skipped/unreadable: {failed_frames}")
        print(f"Session ID: {session_id}")
        print(f"Status: {status}")
        print(f"Elapsed time: {elapsed / 60:.2f} minutes")
        print(f"Average processing speed: {fps:.2f} FPS")

        return status

    except Exception:
        db.finish_session(
            session_id,
            processed_frames,
            status="failed",
        )
        raise


def run_batch(
    sequences,
    max_frames=None,
    db_path="data/traffic_analytics_final.db",
):
    available_sequences = {
        item["sequence_id"]: item["frame_count"]
        for item in list_sequences()
    }

    if sequences is None:
        sequences = list(available_sequences.keys())

    unknown_sequences = [
        sequence_id
        for sequence_id in sequences
        if sequence_id not in available_sequences
    ]

    if unknown_sequences:
        raise ValueError(f"Unknown sequences: {unknown_sequences}")

    if max_frames is not None and max_frames <= 0:
        raise ValueError("--max-frames must be greater than zero.")

    tracker = VehicleTracker()
    db = DatabaseManager(db_path=db_path)

    batch_start = time.perf_counter()

    completed = 0
    partial = 0
    skipped = 0

    print("\nBATCH VEHICLE ANALYTICS")
    print("======================")
    print(f"Sequences selected: {len(sequences)}")
    print(f"Database: {db_path}")

    for index, sequence_id in enumerate(sequences, start=1):
        print(f"\nSequence {index}/{len(sequences)}")

        status = process_sequence(
            sequence_id=sequence_id,
            frame_count=available_sequences[sequence_id],
            max_frames=max_frames,
            tracker=tracker,
            db=db,
        )

        if status == "completed":
            completed += 1
        elif status == "partial":
            partial += 1
        elif status == "skipped":
            skipped += 1

    elapsed = time.perf_counter() - batch_start

    print("\nBATCH PROCESSING FINISHED")
    print("=========================")
    print(f"Completed: {completed}")
    print(f"Partial: {partial}")
    print(f"Skipped: {skipped}")
    print(f"Total elapsed time: {elapsed / 60:.2f} minutes")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Batch vehicle traffic analytics"
    )

    selection = parser.add_mutually_exclusive_group(required=True)

    selection.add_argument(
        "--sequences",
        nargs="+",
        help="Specific sequence IDs to process",
    )

    selection.add_argument(
        "--all",
        action="store_true",
        help="Process all available sequences",
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum frames per sequence",
    )

    parser.add_argument(
        "--db-path",
        default="data/traffic_analytics_final.db",
        help="Database path for batch results",
    )

    args = parser.parse_args()

    run_batch(
        sequences=None if args.all else args.sequences,
        max_frames=args.max_frames,
        db_path=args.db_path,
    )
