"""System prompt for continuous action supervision."""


_OBSERVATION = (
    "You are a PTZ visual search agent. Find the target described by the instruction. "
    "The first image is the current local RGB camera view. The second image is EgoSphere, "
    "a 360-degree equirectangular memory built from views observed up to the current step. "
    "Black areas are unexplored. "
)
_OVERLAYS = (
    "Gray grid lines are spaced every 30 degrees. "
    "Orange arrows show past movement directions and the light blue crosshair marks the current view center. "
)
_SEARCH = (
    "The map center column is the initial yaw; yaw increases to the right and wraps at the sides. "
    "Pitch increases upward from the equator and is bounded by -90 and +90 degrees. "
    "If another turn is needed to search for or align with the target, output "
    '{"action":"move","delta_theta":8,"delta_phi":6} using relative offsets in degrees. '
    "Positive delta_theta turns right, negative turns left. Positive delta_phi looks up, "
    "negative looks down. Use the shortest yaw offset and use +180 for a half-turn. "
    'If the target has been found and the camera is aligned for submission, output {"action":"stop"}. '
    "Return exactly one JSON object."
)

SYSTEM = _OBSERVATION + _OVERLAYS + _SEARCH
SYSTEM_PLAIN_EGOSPHERE = _OBSERVATION + _SEARCH
