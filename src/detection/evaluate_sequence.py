
from collections import defaultdict

from src.detection.dataset_loader import (
    find_annotation,
    iter_annotations,
    get_frame_path,
    get_ignored_regions,
)
from src.detection.vehicle_detector import VehicleDetector
from src.detection.evaluate_detection import (
    calculate_iou,
    calculate_ioa,
)


def evaluate_sequence(
    sequence_id="MVI_20011",
    frame_stride=10,
    max_frames=100,
    iou_threshold=0.5,
    ioa_threshold=0.5,
):

    xml_path = find_annotation(sequence_id)

    # Read all annotations once.
    annotations_by_frame = defaultdict(list)

    for annotation in iter_annotations(xml_path):
        annotations_by_frame[annotation["frame_number"]].append(
            annotation
        )

    ignored_regions = get_ignored_regions(xml_path)

    frame_numbers = sorted(annotations_by_frame.keys())

    sampled_frames = frame_numbers[::frame_stride][:max_frames]

    # Initialize YOLO only once.
    detector = VehicleDetector()

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_ignored = 0
    processed_frames = 0

    for frame_number in sampled_frames:

        image_path = get_frame_path(sequence_id, frame_number)

        if not image_path.exists():
            continue

        ground_truth = [
            item
            for item in annotations_by_frame[frame_number]
            if item["vehicle_type"] == "car"
        ]

        predictions = [
            item
            for item in detector.detect(image_path)
            if item["vehicle_type"] == "car"
        ]

        # Candidate matches.
        candidates = []

        for pred_index, prediction in enumerate(predictions):

            for gt_index, gt in enumerate(ground_truth):

                iou = calculate_iou(prediction, gt)

                if iou >= iou_threshold:
                    candidates.append(
                        (iou, pred_index, gt_index)
                    )

        candidates.sort(reverse=True)

        matched_predictions = set()
        matched_gt = set()

        for iou, pred_index, gt_index in candidates:

            if pred_index in matched_predictions:
                continue

            if gt_index in matched_gt:
                continue

            matched_predictions.add(pred_index)
            matched_gt.add(gt_index)

        # Exclude unmatched predictions in ignored regions.
        ignored_predictions = set()

        for pred_index, prediction in enumerate(predictions):

            if pred_index in matched_predictions:
                continue

            for region in ignored_regions:

                if calculate_ioa(prediction, region) >= ioa_threshold:
                    ignored_predictions.add(pred_index)
                    break

        tp = len(matched_predictions)

        fp = len(predictions) - tp - len(ignored_predictions)

        fn = len(ground_truth) - tp

        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_ignored += len(ignored_predictions)

        processed_frames += 1

        print(
            f"Frame {frame_number}: "
            f"GT={len(ground_truth)}, "
            f"Predictions={len(predictions)}, "
            f"TP={tp}, FP={fp}, FN={fn}"
        )

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp else 0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print("\nSEQUENCE EVALUATION SUMMARY")
    print("---------------------------")
    print("Sequence:", sequence_id)
    print("Frames processed:", processed_frames)
    print("Total TP:", total_tp)
    print("Total FP:", total_fp)
    print("Total FN:", total_fn)
    print("Ignored predictions:", total_ignored)
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")


if __name__ == "__main__":

    evaluate_sequence(
        sequence_id="MVI_20011",
        frame_stride=10,
        max_frames=100
    )
