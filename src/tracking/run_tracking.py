# will process the first 300 consecutive frames of MVI_20011 and save an annotated video.


from pathlib import Path
import cv2

from src.tracking.vehicle_tracker import VehicleTracker
from src.detection.dataset_loader import get_frame_path


def run_tracking(
    sequence_id="MVI_20011",
    total_frames=300
):

    tracker = VehicleTracker()

    output_dir = Path("outputs/videos")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{sequence_id}_tracked.mp4"

    video_writer = None

    unique_track_ids = set()
    processed_frames = 0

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

        tracked_vehicles = tracker.track_frame(frame)

        if video_writer is None:

            height, width = frame.shape[:2]

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            video_writer = cv2.VideoWriter(
                str(output_path),
                fourcc,
                25.0,
                (width, height)
            )

        for vehicle in tracked_vehicles:

            track_id = vehicle["track_id"]
            unique_track_ids.add(track_id)

            x1 = int(vehicle["x1"])
            y1 = int(vehicle["y1"])
            x2 = int(vehicle["x2"])
            y2 = int(vehicle["y2"])

            label = (
                f'ID: {track_id} '
                f'{vehicle["vehicle_type"]} '
                f'{vehicle["confidence"]:.2f}'
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        video_writer.write(frame)
        processed_frames += 1

        if frame_number % 25 == 0:
            print(
                f"Processed frame: {frame_number}, "
                f"vehicles currently tracked: "
                f"{len(tracked_vehicles)}"
            )

    if video_writer is not None:
        video_writer.release()

    print("\nTRACKING SUMMARY")
    print("----------------")
    print("Sequence:", sequence_id)
    print("Frames processed:", processed_frames)
    print("Unique track IDs:", len(unique_track_ids))
    print("Track IDs:", sorted(unique_track_ids))
    print("Output video:", output_path)


if __name__ == "__main__":

    run_tracking(
        sequence_id="MVI_20011",
        total_frames=300
    )
