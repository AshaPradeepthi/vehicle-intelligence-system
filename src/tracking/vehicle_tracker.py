
from src.detection.vehicle_detector import VehicleDetector


class VehicleTracker:

    def __init__(self, confidence=0.1):

        # Reuse the existing YOLO model.
        self.detector = VehicleDetector()

        self.model = self.detector.model
        self.confidence = confidence

        self.vehicle_classes = self.detector.vehicle_classes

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

            # Tracker may not assign IDs in every frame.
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
