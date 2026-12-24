
from src.database.db_manager import DatabaseManager
import json


class AnalyticsQueries:

    def __init__(self, session_id=1, db_path="data/traffic_analytics_final.db"):

        self.db = DatabaseManager(db_path=db_path)
        self.session_id = session_id

    def get_summary(self):

        with self.db.get_connection() as conn:

            cursor = conn.cursor()

            cursor.execute("""
                SELECT summary_json
                FROM traffic_summaries
                WHERE session_id = ?
                ORDER BY summary_id DESC
                LIMIT 1
            """, (self.session_id,))

            result = cursor.fetchone()

            if result:
                return json.loads(result[0])

            return {}

    def get_event_count(self, event_type):

        with self.db.get_connection() as conn:

            cursor = conn.cursor()

            cursor.execute("""
                SELECT COUNT(*)
                FROM vehicle_events
                WHERE session_id = ?
                AND event_type = ?
            """, (self.session_id, event_type))

            return cursor.fetchone()[0]

    def get_vehicle_category_counts(self):

        summary = self.get_summary()

        return summary.get(
            "vehicle_category_counts",
            {}
        )

    def get_total_detections(self):

        with self.db.get_connection() as conn:

            cursor = conn.cursor()

            cursor.execute("""
                SELECT COUNT(*)
                FROM detections
                WHERE session_id = ?
            """, (self.session_id,))

            return cursor.fetchone()[0]

    def get_currently_parked_count(self):

        summary = self.get_summary()

        return summary.get(
            "currently_parked_vehicles",
            0
        )
    
    def get_ever_parked_count(self):

        summary = self.get_summary()

        return summary.get(
            "total_vehicles_ever_parked",
            0
        )
        
    def get_vehicles_inside(self):

        summary = self.get_summary()

        return summary.get(
            "vehicles_currently_inside",
            0
        )

    def get_unique_vehicle_count(self):
        """Return the number of unique tracked vehicles."""
        summary = self.get_summary()

        return summary.get(
            "total_detected_vehicles",
            0
        )



    

if __name__ == "__main__":

    queries = AnalyticsQueries(session_id=1)

    print("TRAFFIC DATABASE QUERIES")
    print("========================")

    print(
        "Total detections:",
        queries.get_total_detections()
    )

    print(
        "Vehicle categories:",
        queries.get_vehicle_category_counts()
    )

    print(
        "Entry events:",
        queries.get_event_count("entry")
    )

    print(
        "Exit events:",
        queries.get_event_count("exit")
    )

    print(
        "Line crossings:",
        queries.get_event_count("line_crossing")
    )

    print(
        "Parking events:",
        queries.get_event_count("parked")
    )

    print("\nComplete analytics summary:")

    print(queries.get_summary())
