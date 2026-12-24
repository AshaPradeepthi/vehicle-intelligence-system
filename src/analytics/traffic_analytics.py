
class TrafficAnalytics:

    def generate_report(
        self,
        unique_track_ids,
        counter,
        parking_detector,
        entry_exit_detector
    ):

        # Tracking statistics.
        total_detected_vehicles = len(unique_track_ids)

        # Counting statistics.
        counting_summary = counter.get_summary()

        total_crossings = counting_summary["total_count"]
        category_counts = counting_summary["category_counts"]

        # Parking statistics.
        currently_parked = parking_detector.get_parked_count()

        ever_parked = parking_detector.get_ever_parked_count()

        # Entry/exit statistics.
        entry_exit_summary = entry_exit_detector.get_summary()

        total_entries = entry_exit_summary["total_entries"]
        total_exits = entry_exit_summary["total_exits"]
        vehicles_inside = entry_exit_summary["vehicles_inside"]

        # Find most frequently counted category.
        if category_counts:

            most_frequent_category = max(
                category_counts,
                key=category_counts.get
            )

        else:

            most_frequent_category = "None"

        report = {
            "total_detected_vehicles": total_detected_vehicles,
            "total_line_crossings": total_crossings,
            "vehicle_category_counts": category_counts,
            "most_frequent_category": most_frequent_category,
            "currently_parked_vehicles": currently_parked,
            "total_vehicles_ever_parked": ever_parked,
            "total_entries": total_entries,
            "total_exits": total_exits,
            "vehicles_currently_inside": vehicles_inside
        }

        return report

    def display_report(self, report):

        print("\nTRAFFIC ACTIVITY ANALYTICS")
        print("==========================")

        print(
            "Total detected vehicles:",
            report["total_detected_vehicles"]
        )

        print(
            "Total line crossings:",
            report["total_line_crossings"]
        )

        print(
            "Vehicle category counts:",
            report["vehicle_category_counts"]
        )

        print(
            "Most frequent category:",
            report["most_frequent_category"]
        )

        print(
            "Currently parked vehicles:",
            report["currently_parked_vehicles"]
        )

        print(
            "Vehicles ever parked:",
            report["total_vehicles_ever_parked"]
        )

        print(
            "Total entries:",
            report["total_entries"]
        )

        print(
            "Total exits:",
            report["total_exits"]
        )

        print(
            "Vehicles currently inside:",
            report["vehicles_currently_inside"]
        )
