
from src.detection.dataset_loader import (
    find_annotation,
    iter_annotations,
    get_frame_path,
    get_ignored_regions,
)
from src.detection.vehicle_detector import VehicleDetector


def calculate_iou(box_a, box_b):

    x_left = max(box_a["x1"], box_b["x1"])
    y_top = max(box_a["y1"], box_b["y1"])

    x_right = min(box_a["x2"], box_b["x2"])
    y_bottom = min(box_a["y2"], box_b["y2"])

    intersection = max(0, x_right - x_left) * max(
        0, y_bottom - y_top
    )

    area_a = (
        (box_a["x2"] - box_a["x1"])
        * (box_a["y2"] - box_a["y1"])
    )

    area_b = (
        (box_b["x2"] - box_b["x1"])
        * (box_b["y2"] - box_b["y1"])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0


def calculate_ioa(prediction, ignored_region):

    x_left = max(prediction["x1"], ignored_region["x1"])
    y_top = max(prediction["y1"], ignored_region["y1"])

    x_right = min(prediction["x2"], ignored_region["x2"])
    y_bottom = min(prediction["y2"], ignored_region["y2"])

    intersection = max(0, x_right - x_left) * max(
        0, y_bottom - y_top
    )

    prediction_area = (
        (prediction["x2"] - prediction["x1"])
        * (prediction["y2"] - prediction["y1"])
    )

    return (
        intersection / prediction_area
        if prediction_area > 0 else 0
    )


def evaluate_frame(
    sequence_id,
    frame_number,
    iou_threshold=0.5,
    ioa_threshold=0.5
):

    xml_path = find_annotation(sequence_id)

    ground_truth = [
        annotation
        for annotation in iter_annotations(xml_path)
        if annotation["frame_number"] == frame_number
        and annotation["vehicle_type"] == "car"
    ]

    ignored_regions = get_ignored_regions(xml_path)

    image_path = get_frame_path(sequence_id, frame_number)

    detector = VehicleDetector()
    predictions = detector.detect(image_path)

    predictions = [
        prediction
        for prediction in predictions
        if prediction["vehicle_type"] == "car"
    ]

    # Match predictions against ground truth first.
    candidates = []

    for pred_index, prediction in enumerate(predictions):

        for gt_index, gt in enumerate(ground_truth):

            iou = calculate_iou(prediction, gt)

            if iou >= iou_threshold:
                candidates.append((iou, pred_index, gt_index))

    candidates.sort(reverse=True)

    matched_gt = set()
    matched_predictions = set()

    for iou, pred_index, gt_index in candidates:

        if pred_index in matched_predictions:
            continue

        if gt_index in matched_gt:
            continue

        matched_predictions.add(pred_index)
        matched_gt.add(gt_index)

    # Identify unmatched predictions inside ignored regions.
    ignored_predictions = set()

    for pred_index, prediction in enumerate(predictions):

        if pred_index in matched_predictions:
            continue

        for region in ignored_regions:

            ioa = calculate_ioa(prediction, region)

            if ioa >= ioa_threshold:
                ignored_predictions.add(pred_index)
                break

    # Calculate metrics after excluding ignored predictions.
    tp = len(matched_predictions)

    fp = (
        len(predictions)
        - tp
        - len(ignored_predictions)
    )

    fn = len(ground_truth) - tp

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print("\nDETECTION EVALUATION")
    print("--------------------")
    print("Sequence:", sequence_id)
    print("Frame:", frame_number)
    print("IoU threshold:", iou_threshold)
    print("IoA threshold:", ioa_threshold)
    print("Ground-truth cars:", len(ground_truth))
    print("Predicted cars:", len(predictions))
    print("True Positives:", tp)
    print("Ignored predictions:", len(ignored_predictions))
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")


if __name__ == "__main__":

    evaluate_frame(
        sequence_id="MVI_20011",
        frame_number=1,
        iou_threshold=0.5,
        ioa_threshold=0.5
    )
