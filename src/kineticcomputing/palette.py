"""Shared figure colours: one hex per condition, imported by every figure (visual conventions)."""

BG, FG, GRID = "#111418", "#e6e6e6", "#2a2f36"
COLOUR = {  # one hex per condition, identical in every figure
    "reference": "#e6e6e6",
    "raw camera (interpolated)": "#ef5350",
    "baseline: Savitzky-Golay": "#ffd54f",
    "model: camera": "#9e9e9e",
    "model: camera+bones": "#ffb74d",
    "model: camera+IMU": "#ba68c8",
    "model: camera+IMU+bones": "#4fc3f7",
    "control: camera+IMU(shifted)+bones": "#8d6e63",
    "wrist: MediaPipe Pose": "#4db6ac",
    "wrist: MediaPipe HandLandmarker": "#f06292",
    "wrist: RTMPose-hand": "#aed581",
    "wrist: HandLandmarker, IR camera": "#7e57c2",
    "subgraph: full_body": "#4fc3f7",
    "subgraph: upper_body": "#7986cb",
    "subgraph: hand_torso": "#ffb74d",
    "subgraph: hand_torso_nohips": "#ffd54f",
    "subgraph: hand21 (hand model)": "#f06292",
    "subgraph: adaptive selector": "#81c784",
    "wind: coast": "#9e9e9e",
    "wind: tPC, learning": "#4fc3f7",
    "wind: tPC, frozen": "#ffb74d",
    "wind: AR stub, learning": "#ba68c8",
    "wind: AR stub, frozen": "#8d6e63",
}
