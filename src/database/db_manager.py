import sqlite3
import json
from pathlib import Path


class DatabaseManager:

    def __init__(self, db_path="data/traffic_analytics.db"):

        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.initialize_database()

    def get_connection(self):

        return sqlite3.connect(self.db_path)

    def initialize_database(self):

        with self.get_connection() as conn:

            cursor = conn.cursor()

            # 1. Video processing sessions
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS video_sessions (
                    session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sequence_id TEXT,
                    total_frames INTEGER DEFAULT 0,
                    start_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    status TEXT DEFAULT 'processing'
                )
            """)

            # 2. Frame-level vehicle detections
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS detections (
                    detection_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER,
                    frame_number INTEGER,
                    track_id INTEGER,
                    vehicle_type TEXT,
                    confidence REAL,
                    x1 REAL,
                    y1 REAL,
                    x2 REAL,
                    y2 REAL,
                    FOREIGN KEY (session_id)
                        REFERENCES video_sessions(session_id)
                )
            """)

            # 3. Vehicle events
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS vehicle_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER,
                    track_id INTEGER,
                    vehicle_type TEXT,
                    event_type TEXT,
                    frame_number INTEGER,
                    event_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (session_id)
                        REFERENCES video_sessions(session_id)
                )
            """)

            # 4. Final analytics summary
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS traffic_summaries (
                    summary_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER,
                    summary_json TEXT,
                    FOREIGN KEY (session_id)
                        REFERENCES video_sessions(session_id)
                )
            """)

            # Indexes improve query performance.
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_detections_session
                ON detections(session_id)
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_events_session
                ON vehicle_events(session_id)
            """)

            conn.commit()

    def create_session(self, sequence_id):

        with self.get_connection() as conn:

            cursor = conn.cursor()

            cursor.execute("""
                INSERT INTO video_sessions (sequence_id)
                VALUES (?)
            """, (sequence_id,))

            return cursor.lastrowid

    def save_detections(
        self,
        session_id,
        frame_number,
        tracked_vehicles
    ):

        records = []

        for vehicle in tracked_vehicles:

            records.append((
                session_id,
                frame_number,
                vehicle["track_id"],
                vehicle["vehicle_type"],
                vehicle["confidence"],
                vehicle["x1"],
                vehicle["y1"],
                vehicle["x2"],
                vehicle["y2"]
            ))

        if not records:
            return

        with self.get_connection() as conn:

            conn.executemany("""
                INSERT INTO detections (
                    session_id,
                    frame_number,
                    track_id,
                    vehicle_type,
                    confidence,
                    x1, y1, x2, y2
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, records)

    def save_event(self, session_id, event):

        with self.get_connection() as conn:

            conn.execute("""
                INSERT INTO vehicle_events (
                    session_id,
                    track_id,
                    vehicle_type,
                    event_type,
                    frame_number
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                session_id,
                event["track_id"],
                event["vehicle_type"],
                event["event"],
                event["frame_number"]
            ))

    def save_summary(self, session_id, report):

        with self.get_connection() as conn:

            conn.execute("""
                INSERT INTO traffic_summaries (
                    session_id,
                    summary_json
                )
                VALUES (?, ?)
            """, (
                session_id,
                json.dumps(report)
            ))

    def finish_session(self, session_id, total_frames):

        with self.get_connection() as conn:

            conn.execute("""
                UPDATE video_sessions
                SET total_frames = ?,
                    status = 'completed'
                WHERE session_id = ?
            """, (total_frames, session_id))