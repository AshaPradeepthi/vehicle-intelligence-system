
class EntryExitDetector:

    def __init__(self, boundary_y=300):

        self.boundary_y = boundary_y

        # Store previous vehicle positions.
        self.previous_positions = {}

        # Store current vehicles inside the monitored area.
        self.vehicles_inside = set()

        # Store entry and exit events.
        self.entry_events = []
        self.exit_events = []

        # Prevent duplicate events.
        self.entered_ids = set()
        self.exited_ids = set()

    def update(self, tracked_vehicles, frame_number):

        new_events = []

        for vehicle in tracked_vehicles:

            track_id = vehicle["track_id"]
            vehicle_type = vehicle["vehicle_type"]

            # Bottom-centre point of bounding box.
            center_y = vehicle["y2"]

            previous_y = self.previous_positions.get(track_id)

            if previous_y is not None:

                # Vehicle crosses boundary from top to bottom.
                if (
                    previous_y < self.boundary_y
                    and center_y >= self.boundary_y
                    and track_id not in self.entered_ids
                ):

                    event = {
                        "track_id": track_id,
                        "vehicle_type": vehicle_type,
                        "event": "entry",
                        "frame_number": frame_number
                    }

                    self.entry_events.append(event)
                    new_events.append(event)

                    self.entered_ids.add(track_id)
                    self.vehicles_inside.add(track_id)

                # Vehicle crosses boundary from bottom to top.
                elif (
                    previous_y > self.boundary_y
                    and center_y <= self.boundary_y
                    and track_id in self.vehicles_inside
                    and track_id not in self.exited_ids
                ):

                    event = {
                        "track_id": track_id,
                        "vehicle_type": vehicle_type,
                        "event": "exit",
                        "frame_number": frame_number
                    }

                    self.exit_events.append(event)
                    new_events.append(event)

                    self.exited_ids.add(track_id)
                    self.vehicles_inside.discard(track_id)

            self.previous_positions[track_id] = center_y

        return new_events

    def get_summary(self):

        return {
            "total_entries": len(self.entry_events),
            "total_exits": len(self.exit_events),
            "vehicles_inside": len(self.vehicles_inside),
            "vehicles_inside_ids": sorted(self.vehicles_inside)
        }
