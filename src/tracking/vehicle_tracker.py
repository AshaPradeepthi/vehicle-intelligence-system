
from src.detection.vehicle_detector import VehicleDetector


class VehicleTracker:

    def __init__(self, confidence=0.1):

        self.detector = VehicleDetector()
        self.model = self.detector.model
        self.confidence = confidence
        self.vehicle_classes = self.detector.vehicle_classes

    def reset_tracker(self):
        """
        Reset ByteTrack state between independent sequences.
        Keep the YOLO model loaded.
        """

        predictor = getattr(self.model, "predictor", None)

        if predictor is None:
            return

        trackers = getattr(predictor, "trackers", [])

        for tracker in trackers:
            tracker.reset()

        # Reset video paths so Ultralytics does not retain
        # the previous sequence's tracking state.
        if hasattr(predictor, "vid_path"):
            predictor.vid_path = [None] * len(trackers)

    def track_frame(self, frame):

        results = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.confidence,
            classes=self.vehicle_classes,
            verbose=False
        )

        tracked_vehicles = []

        for result in results:

            boxes = result.boxes

            if boxes.id is None:
                continue

            coordinates = boxes.xyxy.cpu().tolist()
            class_ids = boxes.cls.int().cpu().tolist()
            confidences = boxes.conf.cpu().tolist()
            track_ids = boxes.id.int().cpu().tolist()

            for box, class_id, confidence, track_id in zip(
                coordinates,
                class_ids,
                confidences,
                track_ids
            ):

                x1, y1, x2, y2 = box

                tracked_vehicles.append({
                    "track_id": track_id,
                    "class_id": class_id,
                    "vehicle_type": self.model.names[class_id],
                    "confidence": confidence,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                })

        return tracked_vehicles
