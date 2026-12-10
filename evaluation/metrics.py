"""Offline action metrics with explicit denominators."""

from models.actions import yaw_error


def summarize(rows):
    valid = correct = true_stop = predicted_stop = expert_stop = expert_move = 0
    yaw, pitch, times = [], [], []
    errors = {}
    for row in rows:
        expected, actual = row["expected"], row.get("action")
        valid += row.get("json_action") is not None
        expert_stop += expected["action"] == "stop"
        expert_move += expected["action"] == "move"
        if row.get("elapsed_seconds") is not None:
            times.append(row["elapsed_seconds"])
        if row.get("error") is not None:
            kind = row["error"]["type"]
            errors[kind] = errors.get(kind, 0) + 1
        if actual is None:
            continue
        correct += actual["action"] == expected["action"]
        if actual["action"] == "stop":
            predicted_stop += 1
            true_stop += expected["action"] == "stop"
        elif expected["action"] == "move":
            yaw.append(yaw_error(actual["delta_theta"], expected["delta_theta"]))
            pitch.append(abs(actual["delta_phi"] - expected["delta_phi"]))

    total = len(rows)
    usable = sum(row.get("action") is not None for row in rows)

    def ratio(numerator, denominator):
        return {"value": numerator / denominator if denominator else None,
                "numerator": numerator, "denominator": denominator}

    return {
        "samples": total, "expert_moves": expert_move, "expert_stops": expert_stop, "errors": errors,
        "json_valid_rate": ratio(valid, total),
        "usable_action_rate": ratio(usable, total),
        "action_type_accuracy": ratio(correct, total),
        "yaw_mae_deg": ratio(sum(yaw), len(yaw)),
        "pitch_mae_deg": ratio(sum(pitch), len(pitch)),
        "stop_precision": ratio(true_stop, predicted_stop),
        "stop_recall": ratio(true_stop, expert_stop),
        "stop_f1": ratio(2 * true_stop, predicted_stop + expert_stop),
        "mean_inference_seconds": ratio(sum(times), len(times)),
    }
