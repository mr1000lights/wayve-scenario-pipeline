"""
Scenario tagging: turns raw ego-motion signals (yaw rate, speed - the
CAN bus/IMU-derived ego-motion signals called out in the JD) into a
maneuver taxonomy, and merges in scene-level context (location, textual
description) into one model-ready, tagged dataset.

This mirrors the "scenario taxonomies... manoeuvre and behaviour labels,
scene classification, event tagging" desirable skill, and the taxonomy
design itself borrows directly from the business-glossary/data-governance
discipline (clear, consistent, standardised definitions) applied to a new
domain.

APPROACH & ASSUMPTIONS:
- Rule-based thresholds on yaw-rate and speed (not ML-based) - a deliberate,
  simple, explainable baseline. In a real system this would likely be a
  learned classifier trained on labelled scenario data.
- Thresholds were tuned empirically against real nuScenes CAN bus signal
  magnitudes (yaw rates here are much smaller than my earlier synthetic
  data assumed - a real intersection turn shows sustained yaw-rate around
  0.10-0.15 rad/s over several seconds, not a sharp spike).
- nuScenes has no formal ground-truth maneuver labels. Instead, each scene
  has a short human-written description (e.g. "...intersection, turn
  left..."). I use that as a qualitative sanity check - not a rigorous
  accuracy metric - by checking whether maneuver keywords mentioned in the
  description were actually detected by the tagger.
"""
import pandas as pd
import numpy as np
import json

TAXONOMY = {
    "maneuver_labels": ["cruise", "turn_left", "turn_right", "lane_change_left", "lane_change_right", "stop"],
}

YAW_RATE_TURN_THRESHOLD = 0.10        # rad/s - sustained -> turn (tuned against real data, see module docstring)
YAW_RATE_LANE_CHANGE_THRESHOLD = 0.04  # rad/s - moderate, brief -> lane change
SPEED_STOP_THRESHOLD = 1.0             # m/s
MIN_SEGMENT_SAMPLES = 10               # smoothing: ignore blips shorter than this (CAN bus is 50Hz, so 10 samples = 0.2s)

DESCRIPTION_KEYWORDS = {
    "turn left": "turn_left",
    "turn right": "turn_right",
    "turning": None,  # direction ambiguous from text alone; flagged but not matched to a specific label
}


def classify_sample(yaw_rate, speed):
    if speed < SPEED_STOP_THRESHOLD:
        return "stop"
    if abs(yaw_rate) >= YAW_RATE_TURN_THRESHOLD:
        return "turn_left" if yaw_rate > 0 else "turn_right"
    if abs(yaw_rate) >= YAW_RATE_LANE_CHANGE_THRESHOLD:
        return "lane_change_left" if yaw_rate > 0 else "lane_change_right"
    return "cruise"


def smooth_labels(labels, min_len=MIN_SEGMENT_SAMPLES):
    """Collapse short spurious label flips into the surrounding label."""
    labels = labels.copy()
    n = len(labels)
    i = 0
    while i < n:
        j = i
        while j < n and labels[j] == labels[i]:
            j += 1
        if (j - i) < min_len and i > 0:
            labels[i:j] = [labels[i - 1]] * (j - i)
        i = j
    return labels


def labels_to_segments(timestamps, labels):
    segments = []
    start_idx = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start_idx]:
            segments.append((float(timestamps[start_idx]), float(timestamps[i - 1]), labels[start_idx]))
            start_idx = i
    return segments


def check_description_match(description, distinct_maneuvers_present):
    """Qualitative sanity check: does the human-written scene description
    mention a maneuver our tagger actually detected?"""
    if not isinstance(description, str):
        return {}
    desc_lower = description.lower()
    matches = {}
    for phrase, label in DESCRIPTION_KEYWORDS.items():
        if phrase in desc_lower:
            if label is None:
                matches[phrase] = "mentioned (direction ambiguous from text)"
            else:
                matches[phrase] = "detected" if label in distinct_maneuvers_present else "NOT detected"
    return matches


def tag_scene(ego_g, meta_row):
    ego_g = ego_g.sort_values("timestamp").reset_index(drop=True)
    if ego_g.empty:
        return None
    raw_labels = [classify_sample(r.yaw_rate_rad_s, r.speed_mps) for r in ego_g.itertuples()]
    smoothed = smooth_labels(raw_labels)
    pred_segments = labels_to_segments(ego_g.timestamp.values, smoothed)

    maneuver_counts = pd.Series(smoothed).value_counts().to_dict()
    distinct_maneuvers = sorted(set(smoothed))

    description_check = check_description_match(meta_row.description, distinct_maneuvers)

    return {
        "scene_id": meta_row.scene_id,
        "location": meta_row.location,
        "description": meta_row.description,
        "duration_s": meta_row.duration_s,
        "predicted_segments": json.dumps([{"start_t": round(s, 2), "end_t": round(e, 2), "label": l} for s, e, l in pred_segments]),
        "dominant_maneuver": max(maneuver_counts, key=maneuver_counts.get) if maneuver_counts else None,
        "distinct_maneuvers_present": distinct_maneuvers,
        "description_keyword_check": description_check,
    }


def run_tagging(ego_motion_df, meta_df):
    tagged_rows = []
    for meta_row in meta_df.itertuples():
        ego_g = ego_motion_df[ego_motion_df.scene_id == meta_row.scene_id]
        row = tag_scene(ego_g, meta_row)
        if row is not None:
            tagged_rows.append(row)
    return pd.DataFrame(tagged_rows)


if __name__ == "__main__":
    from load_nuscenes import load_all
    ego_motion, ego_pose_kf, camera, meta = load_all(max_scenes=2)
    tagged = run_tagging(ego_motion, meta)
    print(f"Tagged {len(tagged)} scenes\n")
    for row in tagged.itertuples():
        print(f"{row.scene_id} ({row.location})")
        print(f"  description: {row.description}")
        print(f"  distinct maneuvers detected: {row.distinct_maneuvers_present}")
        print(f"  description keyword check: {row.description_keyword_check}")
        print()
