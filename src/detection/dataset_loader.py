
from pathlib import Path
import xml.etree.ElementTree as ET


DATASET_ROOT = Path("data/raw/UA-DETRAC")

IMAGE_ROOT = (
    DATASET_ROOT / "DETRAC-Images" / "DETRAC-Images"
)

TRAIN_ANNOTATION_ROOT = (
    DATASET_ROOT / "DETRAC-Train-Annotations-XML"
)


def find_annotation(sequence_id: str) -> Path:
    """Find the XML annotation file for a sequence."""

    matches = list(
        TRAIN_ANNOTATION_ROOT.rglob(f"{sequence_id}.xml")
    )

    if not matches:
        raise FileNotFoundError(
            f"Annotation not found: {sequence_id}"
        )

    return matches[0]


def iter_annotations(xml_path: Path):
    """
    Read annotations frame by frame.

    Yields one dictionary for each annotated vehicle.
    """

    tree = ET.parse(xml_path)
    root = tree.getroot()

    sequence_id = root.attrib["name"]

    for frame in root.findall("frame"):

        frame_number = int(frame.attrib["num"])

        target_list = frame.find("target_list")

        if target_list is None:
            continue

        for target in target_list.findall("target"):

            box = target.find("box")
            attribute = target.find("attribute")

            if box is None:
                continue

            left = float(box.attrib["left"])
            top = float(box.attrib["top"])
            width = float(box.attrib["width"])
            height = float(box.attrib["height"])

            vehicle_type = (
                attribute.attrib.get("vehicle_type", "unknown")
                if attribute is not None
                else "unknown"
            )

            yield {
                "sequence_id": sequence_id,
                "frame_number": frame_number,
                "track_id": int(target.attrib["id"]),
                "vehicle_type": vehicle_type,
                "x1": left,
                "y1": top,
                "x2": left + width,
                "y2": top + height,
            }


def get_frame_path(sequence_id: str, frame_number: int) -> Path:
    """Return the corresponding JPG image path."""

    return (
        IMAGE_ROOT
        / sequence_id
        / f"img{frame_number:05d}.jpg"
    )


if __name__ == "__main__":

    sequence_id = "MVI_20011"

    xml_path = find_annotation(sequence_id)

    print("Annotation:", xml_path)

    annotations = iter_annotations(xml_path)

    for index, annotation in enumerate(annotations):

        print(annotation)

        if index == 4:
            break

    image_path = get_frame_path(sequence_id, 1)

    print("\nFirst frame:", image_path)
    print("Image exists:", image_path.exists())



def get_ignored_regions(xml_path: Path):
    """Extract regions excluded from evaluation."""

    tree = ET.parse(xml_path)
    root = tree.getroot()

    ignored_region = root.find("ignored_region")

    if ignored_region is None:
        return []

    regions = []

    for box in ignored_region.findall("box"):

        left = float(box.attrib["left"])
        top = float(box.attrib["top"])
        width = float(box.attrib["width"])
        height = float(box.attrib["height"])

        regions.append({
            "x1": left,
            "y1": top,
            "x2": left + width,
            "y2": top + height
        })

    return regions


def list_sequences():
    """Return all dataset sequences containing JPG frames."""

    if not IMAGE_ROOT.exists():
        raise FileNotFoundError(
            f"Image directory not found: {IMAGE_ROOT}"
        )

    sequences = []

    for folder in sorted(IMAGE_ROOT.iterdir()):
        if not folder.is_dir():
            continue

        frame_paths = sorted(folder.glob("img*.jpg"))

        if frame_paths:
            sequences.append({
                "sequence_id": folder.name,
                "frame_count": len(frame_paths)
            })

    return sequences