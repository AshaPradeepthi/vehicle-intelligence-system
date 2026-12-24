
class ParkingDetector:

    def __init__(
        self,
        roi=(200, 200, 800, 500),
        stationary_threshold=5,
        fps=25,
        movement_threshold=10
    ):

        self.roi = roi
        self.stationary_threshold = stationary_threshold
        self.fps = fps
        self.movement_threshold = movement_threshold

        # Store vehicle position and stationary history.
        self.vehicle_history = {}

        # Vehicles currently classified as parked.
        self.parked_vehicles = set()

        # All vehicles that were identified as parked.
        self.ever_parked_ids = set()

    def update(self, tracked_vehicles, frame_number):

        newly_parked = []

        x_min, y_min, x_max, y_max = self.roi

        for vehicle in tracked_vehicles:

            track_id = vehicle["track_id"]

            # Bottom-centre point of vehicle.
            center_x = (
                vehicle["x1"] + vehicle["x2"]
            ) / 2

            center_y = vehicle["y2"]

            # Check whether vehicle is inside parking ROI.
            inside_roi = (
                x_min <= center_x <= x_max
                and y_min <= center_y <= y_max
            )

            if not inside_roi:

                self.vehicle_history.pop(track_id, None)
                self.parked_vehicles.discard(track_id)

                continue

            # Initialize history for a new vehicle.
            if track_id not in self.vehicle_history:

                self.vehicle_history[track_id] = {
                    "start_frame": frame_number,
                    "last_x": center_x,
                    "last_y": center_y
                }

                continue

            history = self.vehicle_history[track_id]

            # Calculate movement between consecutive observations.
            movement = (
                (center_x - history["last_x"]) ** 2
                +
                (center_y - history["last_y"]) ** 2
            ) ** 0.5

            if movement > self.movement_threshold:

                # Vehicle is moving: reset stationary duration.
                history["start_frame"] = frame_number

                self.parked_vehicles.discard(track_id)

            else:

                stationary_frames = (
                    frame_number - history["start_frame"]
                )

                stationary_seconds = (
                    stationary_frames / self.fps
                )

                # Mark vehicle as parked after threshold.
                if (
                    stationary_seconds >= self.stationary_threshold
                    and track_id not in self.parked_vehicles
                ):

                    self.parked_vehicles.add(track_id)

                    # Preserve historical parking information.
                    self.ever_parked_ids.add(track_id)

                    newly_parked.append({
                        "track_id": track_id,
                        "vehicle_type": vehicle["vehicle_type"],
                        "stationary_seconds": stationary_seconds
                    })

            # Update the latest vehicle position.
            history["last_x"] = center_x
            history["last_y"] = center_y

        return newly_parked

    def get_parked_count(self):

        return len(self.parked_vehicles)

    def get_ever_parked_count(self):

        return len(self.ever_parked_ids)
