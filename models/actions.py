"""Continuous PTZ action validation for training labels and model replies."""

import json

def parse_action(text):
    def unique_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("duplicate JSON fields")
        return fields

    action = json.loads(text, object_pairs_hook=unique_fields)
    if not isinstance(action, dict):
        raise ValueError("expected an action object")
    if action == {"action": "stop"}:
        return action
    if action.keys() != {"action", "delta_theta", "delta_phi"} or action["action"] != "move":
        raise ValueError("invalid action fields")
    for field in ("delta_theta", "delta_phi"):
        value = action[field]
        if type(value) not in (int, float) or not -180 <= value <= 180:
            raise ValueError(f"invalid {field}: {value!r}")
    if action["delta_theta"] == -180:
        raise ValueError("use +180 for a yaw half-turn")
    return action


def yaw_error(predicted, expected):
    return abs((predicted - expected + 180) % 360 - 180)
