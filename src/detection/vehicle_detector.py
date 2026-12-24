from pathlib import Path
from ultralytics import YOLO
import cv2


class VehicleDetector:

    def __init__(
        self,
        model_name="yolo11n.pt",
        confidence=0.35
    ):
        self.model = YOLO(model_name)
        self.confidence = confidence

        # COCO class IDs:
        # 2 = car, 5 = bus, 7 = truck
        self.vehicle_classes = [2, 5, 7]

    def detect(self, image_path):

        results = self.model.predict(
            source=str(image_path),
            conf=self.confidence,
            classes=self.vehicle_classes,
            verbose=False
        )

        detections = []

        for result in results:

            for box in result.boxes:

                x1, y1, x2, y2 = (
                    box.xyxy[0].cpu().tolist()
                )

                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())

                detections.append({
                    "class_id": class_id,
                    "vehicle_type": self.model.names[class_id],
                    "confidence": confidence,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                })

        return detections


if __name__ == "__main__":

    image_path = Path(
        "data/raw/UA-DETRAC/DETRAC-Images/"
        "DETRAC-Images/MVI_20011/img00001.jpg"
    )

    detector = VehicleDetector()

    detections = detector.detect(image_path)

    image = cv2.imread(str(image_path))

    for detection in detections:

        x1 = int(detection["x1"])
        y1 = int(detection["y1"])
        x2 = int(detection["x2"])
        y2 = int(detection["y2"])

        label = (
            f'{detection["vehicle_type"]} '
            f'{detection["confidence"]:.2f}'
        )

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            2
        )

        cv2.putText(
            image,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            2
        )

    output_dir = Path("outputs/visualizations")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "yolo_detection_MVI_20011.jpg"

    cv2.imwrite(str(output_path), image)

    print("Total detections:", len(detections))

    for detection in detections:
        print(detection)

    print("Saved visualization:", output_path)
