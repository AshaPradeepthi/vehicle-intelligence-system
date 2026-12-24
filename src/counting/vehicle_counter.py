
class VehicleCounter:

    def __init__(self, line_y=300):

        self.line_y = line_y

        # Store the previous position of every vehicle.
        self.previous_positions = {}

        # Prevent counting the same vehicle twice.
        self.counted_ids = set()

        # Category-wise counts.
        self.category_counts = {}

        self.total_count = 0

    def update(self, tracked_vehicles):

        new_crossings = []

        for vehicle in tracked_vehicles:

            track_id = vehicle["track_id"]
            vehicle_type = vehicle["vehicle_type"]

            # Bottom-centre point of bounding box.
            center_y = vehicle["y2"]

            previous_y = self.previous_positions.get(
                track_id
            )

            # Check whether the vehicle crossed the line.
            if previous_y is not None:

                crossed_line = (
                    (previous_y < self.line_y <= center_y)
                    or
                    (previous_y > self.line_y >= center_y)
                )

                if (
                    crossed_line
                    and track_id not in self.counted_ids
                ):

                    self.counted_ids.add(track_id)

                    self.total_count += 1

                    self.category_counts[vehicle_type] = (
                        self.category_counts.get(
                            vehicle_type, 0
                        ) + 1
                    )

                    new_crossings.append(vehicle)

            # Update position history.
            self.previous_positions[track_id] = center_y

        return new_crossings

    def get_summary(self):

        return {
            "total_count": self.total_count,
            "category_counts": self.category_counts,
            "counted_ids": sorted(self.counted_ids)
        }
