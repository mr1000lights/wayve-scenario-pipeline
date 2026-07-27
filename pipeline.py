"""
End-to-end pipeline: load real nuScenes scenes -> run data quality checks
-> tag scenarios -> publish a structured, model-ready dataset (Parquet)
with quality flags attached, plus a coverage/diversity report.

This is the logic an Airflow DAG (see dags/scenario_pipeline_dag.py) would
orchestrate as separate tasks in production; here it's runnable directly
for local development/testing, same as you'd unit-test each task locally
before wiring it into Airflow.

Defaults to a small sample (max_scenes) rather than the full mini split -
see load_nuscenes.load_all() - so local iteration stays fast. Pass
max_scenes=None to run the full 10-scene mini split.
"""
import os
import json
import pandas as pd

from load_nuscenes import load_all
from data_quality import run_quality_checks
from scenario_tagging import run_tagging

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")


def run_pipeline(max_scenes=2):
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    print(f"[1/4] Loading nuScenes data (max_scenes={max_scenes})...")
    ego_motion, ego_pose_kf, camera, meta = load_all(max_scenes=max_scenes)

    print("[2/4] Running data quality checks on raw sensor logs...")
    quality_result = run_quality_checks(ego_motion, ego_pose_kf, camera)
    with open(os.path.join(OUTPUTS_DIR, "quality_report.json"), "w") as f:
        json.dump(quality_result, f, indent=2)

    print("[3/4] Tagging scenarios from CAN bus ego-motion signals...")
    tagged_df = run_tagging(ego_motion, meta)
    flagged_ids = set(quality_result["summary"]["flagged_scene_ids"])
    tagged_df["quality_flagged"] = tagged_df.scene_id.isin(flagged_ids)

    print("[4/4] Publishing model-ready dataset...")
    out_path = os.path.join(PROCESSED_DIR, "tagged_scenes.parquet")
    tagged_df.to_parquet(out_path, index=False)

    coverage_report = build_coverage_report(tagged_df, quality_result["summary"])
    with open(os.path.join(OUTPUTS_DIR, "coverage_report.json"), "w") as f:
        json.dump(coverage_report, f, indent=2)

    print("\nPipeline complete.")
    print(f"  Published dataset: {out_path} ({len(tagged_df)} scenes)")
    print(f"  Quality report:    outputs/quality_report.json")
    print(f"  Coverage report:   outputs/coverage_report.json")
    return tagged_df, quality_result, coverage_report


def compute_maneuver_time_coverage(tagged_df):
    """Total time (seconds) spent in each maneuver across all scenes - a real
    scenario-diversity/coverage signal, unlike 'dominant maneuver per scene'
    (which is trivially always 'cruise', the majority driving state)."""
    totals = {}
    for row in tagged_df.itertuples():
        segments = json.loads(row.predicted_segments)
        for seg in segments:
            dur = seg["end_t"] - seg["start_t"]
            totals[seg["label"]] = totals.get(seg["label"], 0.0) + dur
    total_time = sum(totals.values())
    if total_time == 0:
        return {}
    return {
        label: {"seconds": round(secs, 1), "pct_of_dataset": round(100 * secs / total_time, 1)}
        for label, secs in sorted(totals.items(), key=lambda kv: -kv[1])
    }


def build_coverage_report(tagged_df, quality_summary):
    clean_df = tagged_df[~tagged_df.quality_flagged]

    description_matches = {"detected": 0, "not_detected": 0, "ambiguous": 0}
    for check in tagged_df.description_keyword_check:
        for phrase, result in check.items():
            if result == "detected":
                description_matches["detected"] += 1
            elif result == "NOT detected":
                description_matches["not_detected"] += 1
            else:
                description_matches["ambiguous"] += 1

    return {
        "total_scenes": len(tagged_df),
        "clean_scenes_available_for_training": len(clean_df),
        "flagged_scenes_excluded_or_needing_review": int(tagged_df.quality_flagged.sum()),
        "location_distribution_all": tagged_df.location.value_counts().to_dict(),
        "maneuver_time_coverage_seconds_and_pct": compute_maneuver_time_coverage(tagged_df),
        "description_keyword_sanity_check": description_matches,
        "quality_issue_totals": quality_summary["issue_totals"],
    }


if __name__ == "__main__":
    run_pipeline(max_scenes=2)
