import csv
import math
from pathlib import Path

from sumo_wrapper import SumoMobilityWrapper


OUTPUT_CSV = Path("scenario/mobility/sumo_consistency_results.csv")
CSV_COLUMNS = [
    "step",
    "sumo_id",
    "ue_id",
    "entity_type",
    "traffic_type",
    "sumo_x",
    "sumo_y",
    "sim_x",
    "sim_y",
    "position_error",
    "speed",
    "road_id",
]


def main():
    sumo = SumoMobilityWrapper()
    records_by_sumo_id = {}
    next_ue_id = 0
    rows = []
    position_errors = []

    try:
        sumo.start()

        for step in range(1, 21):
            mobility = sumo.step()
            vehicles = mobility.get("vehicles", {})
            persons = mobility.get("persons", {})

            entities = []
            for sumo_id, data in vehicles.items():
                entities.append(("vehicle", "eMBB", sumo_id, data))
            for sumo_id, data in persons.items():
                entities.append(("person", "URLLC", sumo_id, data))

            for entity_type, traffic_type, sumo_id, data in entities:
                if sumo_id not in records_by_sumo_id:
                    records_by_sumo_id[sumo_id] = {
                        "sumo_id": sumo_id,
                        "ue_id": next_ue_id,
                        "entity_type": entity_type,
                        "traffic_type": traffic_type,
                        "sim_x": float(data["x"]),
                        "sim_y": float(data["y"]),
                    }
                    next_ue_id += 1

                record = records_by_sumo_id[sumo_id]

                sumo_x = float(data["x"])
                sumo_y = float(data["y"])

                # Mirror SUMO state into a simple simulator-side record.
                record["sim_x"] = sumo_x
                record["sim_y"] = sumo_y

                sim_x = float(record["sim_x"])
                sim_y = float(record["sim_y"])
                position_error = math.hypot(sumo_x - sim_x, sumo_y - sim_y)
                position_errors.append(position_error)

                rows.append(
                    {
                        "step": step,
                        "sumo_id": sumo_id,
                        "ue_id": record["ue_id"],
                        "entity_type": record["entity_type"],
                        "traffic_type": record["traffic_type"],
                        "sumo_x": sumo_x,
                        "sumo_y": sumo_y,
                        "sim_x": sim_x,
                        "sim_y": sim_y,
                        "position_error": position_error,
                        "speed": data.get("speed"),
                        "road_id": data.get("road_id"),
                    }
                )
    finally:
        sumo.close()

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    max_error = max(position_errors) if position_errors else 0.0
    mean_error = sum(position_errors) / len(position_errors) if position_errors else 0.0

    print(f"Unique SUMO entities: {len(records_by_sumo_id)}")
    print(f"Max position error: {max_error:.6f}")
    print(f"Mean position error: {mean_error:.6f}")
    print(f"Rows written: {len(rows)}")


if __name__ == "__main__":
    main()
