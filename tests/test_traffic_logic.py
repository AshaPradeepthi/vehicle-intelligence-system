
import pytest

from src.counting.vehicle_counter import VehicleCounter
from src.parking.parking_detector import ParkingDetector
from src.entry_exit.entry_exit_detector import EntryExitDetector
from src.database.db_manager import DatabaseManager


def create_vehicle(track_id=1, vehicle_type="car", y2=290):
    """Create a simulated tracked vehicle."""

    return {
        "track_id": track_id,
        "vehicle_type": vehicle_type,
        "class_id": 2,
        "confidence": 0.90,
        "x1": 250,
        "y1": y2 - 100,
        "x2": 350,
        "y2": y2
    }


# --------------------------------------------------
# 1. VEHICLE COUNTING TESTS
# --------------------------------------------------

def test_vehicle_crosses_line():
    counter = VehicleCounter(line_y=300)

    counter.update([create_vehicle(y2=290)])

    crossings = counter.update([create_vehicle(y2=310)])

    assert len(crossings) == 1
    assert counter.get_summary()["total_count"] == 1


def test_vehicle_is_not_counted_twice():
    counter = VehicleCounter(line_y=300)

    counter.update([create_vehicle(y2=290)])
    counter.update([create_vehicle(y2=310)])
    crossings = counter.update([create_vehicle(y2=320)])

    assert len(crossings) == 0
    assert counter.get_summary()["total_count"] == 1


# --------------------------------------------------
# 2. PARKING DETECTION TESTS
# --------------------------------------------------

def test_vehicle_becomes_parked_after_threshold():
    parking = ParkingDetector(
        roi=(100, 100, 500, 500),
        stationary_threshold=2,
        fps=1,
        movement_threshold=10
    )

    parking.update([create_vehicle(y2=290)], frame_number=1)
    parking.update([create_vehicle(y2=290)], frame_number=2)

    newly_parked = parking.update(
        [create_vehicle(y2=290)],
        frame_number=3
    )

    assert len(newly_parked) == 1
    assert parking.get_parked_count() == 1
    assert parking.get_ever_parked_count() == 1


def test_moving_vehicle_is_not_marked_parked():
    parking = ParkingDetector(
        roi=(100, 100, 500, 500),
        stationary_threshold=2,
        fps=1,
        movement_threshold=10
    )

    parking.update([create_vehicle(y2=290)], frame_number=1)

    parking.update(
        [create_vehicle(y2=290)],
        frame_number=2
    )

    parking.update(
        [create_vehicle(y2=330)],
        frame_number=3
    )

    assert parking.get_parked_count() == 0


# --------------------------------------------------
# 3. ENTRY AND EXIT TESTS
# --------------------------------------------------

def test_vehicle_entry_detection():
    detector = EntryExitDetector(boundary_y=300)

    detector.update(
        [create_vehicle(y2=290)],
        frame_number=1
    )

    events = detector.update(
        [create_vehicle(y2=310)],
        frame_number=2
    )

    assert len(events) == 1
    assert events[0]["event"] == "entry"
    assert detector.get_summary()["total_entries"] == 1
    assert detector.get_summary()["vehicles_inside"] == 1


def test_vehicle_exit_detection():
    detector = EntryExitDetector(boundary_y=300)

    detector.update(
        [create_vehicle(y2=290)],
        frame_number=1
    )

    detector.update(
        [create_vehicle(y2=310)],
        frame_number=2
    )

    events = detector.update(
        [create_vehicle(y2=290)],
        frame_number=3
    )

    assert len(events) == 1
    assert events[0]["event"] == "exit"

    summary = detector.get_summary()

    assert summary["total_entries"] == 1
    assert summary["total_exits"] == 1
    assert summary["vehicles_inside"] == 0


# --------------------------------------------------
# 4. DATABASE TESTS
# --------------------------------------------------

def test_database_operations(tmp_path):
    db_path = tmp_path / "test_traffic.db"

    db = DatabaseManager(db_path=str(db_path))

    session_id = db.create_session("TEST_VIDEO")

    vehicle = create_vehicle()

    db.save_detections(
        session_id,
        frame_number=1,
        tracked_vehicles=[vehicle]
    )

    db.save_event(
        session_id,
        {
            "track_id": 1,
            "vehicle_type": "car",
            "event": "entry",
            "frame_number": 1
        }
    )

    summary = {
        "total_detected_vehicles": 1,
        "total_entries": 1
    }

    db.save_summary(session_id, summary)
    db.finish_session(session_id, total_frames=10)

    with db.get_connection() as conn:

        cursor = conn.cursor()

        cursor.execute(
            "SELECT COUNT(*) FROM detections WHERE session_id = ?",
            (session_id,)
        )

        assert cursor.fetchone()[0] == 1

        cursor.execute(
            "SELECT COUNT(*) FROM vehicle_events WHERE session_id = ?",
            (session_id,)
        )

        assert cursor.fetchone()[0] == 1

        cursor.execute(
            "SELECT status, total_frames FROM video_sessions "
            "WHERE session_id = ?",
            (session_id,)
        )

        result = cursor.fetchone()

        assert result == ("completed", 10)

        cursor.execute(
            "SELECT summary_json FROM traffic_summaries "
            "WHERE session_id = ?",
            (session_id,)
        )

        assert cursor.fetchone()[0] is not None


def test_vehicle_not_counted_again_in_opposite_direction():
    counter = VehicleCounter(line_y=300)

    counter.update([create_vehicle(y2=290)])
    counter.update([create_vehicle(y2=310)])

    # Vehicle crosses back in the opposite direction.
    crossings = counter.update([create_vehicle(y2=290)])

    assert len(crossings) == 0
    assert counter.get_summary()["total_count"] == 1


def test_two_vehicles_are_counted_independently():
    counter = VehicleCounter(line_y=300)

    counter.update([
        create_vehicle(track_id=1, y2=290),
        create_vehicle(track_id=2, y2=280)
    ])

    crossings = counter.update([
        create_vehicle(track_id=1, y2=310),
        create_vehicle(track_id=2, y2=320)
    ])

    assert len(crossings) == 2
    assert counter.get_summary()["total_count"] == 2
