
from src.database.db_manager import DatabaseManager


def verify_database():

    db = DatabaseManager()

    with db.get_connection() as conn:

        cursor = conn.cursor()

        # 1. Check video sessions.
        cursor.execute("""
            SELECT * FROM video_sessions
        """)

        sessions = cursor.fetchall()

        print("\nVIDEO SESSIONS")
        print("================")

        for session in sessions:
            print(session)

        # 2. Count saved detections.
        cursor.execute("""
            SELECT COUNT(*)
            FROM detections
            WHERE session_id = 1
        """)

        detection_count = cursor.fetchone()[0]

        print("\nTOTAL DETECTIONS:", detection_count)

        # 3. Count events by event type.
        cursor.execute("""
            SELECT event_type, COUNT(*)
            FROM vehicle_events
            WHERE session_id = 1
            GROUP BY event_type
        """)

        events = cursor.fetchall()

        print("\nVEHICLE EVENTS")
        print("================")

        for event in events:
            print(f"{event[0]}: {event[1]}")

        # 4. Retrieve final analytics summary.
        cursor.execute("""
            SELECT summary_json
            FROM traffic_summaries
            WHERE session_id = 1
        """)

        summary = cursor.fetchone()

        print("\nFINAL ANALYTICS SUMMARY")
        print("========================")

        if summary:
            print(summary[0])
        else:
            print("No summary found.")

        # 5. Check session status.
        cursor.execute("""
            SELECT status, total_frames
            FROM video_sessions
            WHERE session_id = 1
        """)

        status = cursor.fetchone()

        print("\nSESSION STATUS")
        print("================")
        print("Status:", status[0])
        print("Frames:", status[1])


if __name__ == "__main__":
    verify_database()
