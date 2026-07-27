"""
Data quality checks for AV sensor logs (real nuScenes data).

Checks implemented (mapped to the JD's "data quality checks, validation
processes, and monitoring... high-quality, complete, consistent, traceable"):

1. Timestamp monotonicity per scene per sensor (clock sync issues)
2. Duplicate frames (camera)
3. Cross-sensor synchronization gaps (CAN bus ego-motion vs LIDAR-linked
   ego_pose vs camera) - two independent positioning subsystems, exactly
   the kind of cross-check a real AV data platform needs.
4. Missing-data windows / dropout (ego_pose_keyframe gaps beyond expected
   sample interval)
5. Physically implausible ego-motion (speed/yaw-rate outlier jumps)

Takes DataFrames directly (from load_nuscenes.load_all()) rather than
reading from disk, since this now runs against real, in-memory nuScenes
data rather than synthetic parquet files.
"""
import pandas as pd
import numpy as np

EXPECTED_DT_EGO_POSE = 0.05   # LIDAR-linked ego_pose: ~20Hz -> ~0.05s spacing
DT_TOLERANCE = 2.0            # allow up to 2x expected spacing before flagging a gap
MAX_PLAUSIBLE_SPEED = 40.0    # m/s (~144 km/h) - sanity ceiling
MAX_PLAUSIBLE_YAW_RATE = 1.5  # rad/s


def check_monotonicity(df, time_col="timestamp"):
    diffs = df[time_col].diff().dropna()
    return int((diffs < 0).sum())


def check_duplicates(df, key_cols):
    return int(df.duplicated(subset=key_cols).sum())


def check_gaps(df, time_col="timestamp", expected_dt=EXPECTED_DT_EGO_POSE, tolerance=DT_TOLERANCE):
    # Must sort chronologically first: sample_data (and anything derived from
    # it, like ego_pose_keyframe) is not guaranteed to be in timestamp order
    # in the raw nuScenes tables - only CAN bus messages are pre-sorted.
    diffs = df.sort_values(time_col)[time_col].diff().dropna()
    gap_mask = diffs > (expected_dt * tolerance)
    return int(gap_mask.sum()), float(diffs[gap_mask].max()) if gap_mask.any() else 0.0


def check_cross_sensor_sync(ego_motion_df, ego_pose_kf_df, cam_df):
    """Flag scenes where the two independent positioning streams (CAN bus
    50Hz pose vs LIDAR-linked ego_pose) or the camera stream diverge in
    coverage - e.g. one stream has data the other is missing for a window."""
    issues = {}
    for scene_id, em_g in ego_motion_df.groupby("scene_id"):
        kf_g = ego_pose_kf_df[ego_pose_kf_df.scene_id == scene_id]
        cam_g = cam_df[cam_df.scene_id == scene_id]

        em_span = (em_g.timestamp.max() - em_g.timestamp.min()) if len(em_g) else 0
        kf_span = (kf_g.timestamp.max() - kf_g.timestamp.min()) if len(kf_g) else 0
        span_mismatch = abs(em_span - kf_span)

        if span_mismatch > 1.0 or kf_g.empty or em_g.empty:
            issues[scene_id] = {
                "ego_motion_samples": len(em_g),
                "ego_pose_keyframe_samples": len(kf_g),
                "camera_frames": len(cam_g),
                "coverage_span_mismatch_s": round(float(span_mismatch), 3),
            }
    return issues


def check_ego_motion_outliers(df):
    speed_outliers = int((df.speed_mps.abs() > MAX_PLAUSIBLE_SPEED).sum())
    yaw_outliers = int((df.yaw_rate_rad_s.abs() > MAX_PLAUSIBLE_YAW_RATE).sum())
    return speed_outliers, yaw_outliers


def run_quality_checks(ego_motion_df, ego_pose_kf_df, cam_df):
    report = {}
    flagged_scenes = set()

    for scene_id, em_g in ego_motion_df.groupby("scene_id"):
        kf_g = ego_pose_kf_df[ego_pose_kf_df.scene_id == scene_id]
        cam_g = cam_df[cam_df.scene_id == scene_id]

        mono_violations = check_monotonicity(em_g)
        dup_frames = check_duplicates(cam_g, ["scene_id", "frame_id"])
        n_gaps, max_gap = check_gaps(kf_g)
        speed_out, yaw_out = check_ego_motion_outliers(em_g)

        scene_report = {
            "timestamp_monotonicity_violations": mono_violations,
            "duplicate_camera_frames": dup_frames,
            "ego_pose_gap_count": n_gaps,
            "ego_pose_max_gap_s": round(max_gap, 3),
            "speed_outliers": speed_out,
            "yaw_rate_outliers": yaw_out,
        }
        is_flagged = any([
            mono_violations > 0, dup_frames > 0, n_gaps > 0, speed_out > 0, yaw_out > 0,
        ])
        scene_report["flagged"] = is_flagged
        if is_flagged:
            flagged_scenes.add(scene_id)
        report[scene_id] = scene_report

    sync_issues = check_cross_sensor_sync(ego_motion_df, ego_pose_kf_df, cam_df)
    for scene_id, sync_info in sync_issues.items():
        report.setdefault(scene_id, {})["cross_sensor_sync"] = sync_info
        report[scene_id]["flagged"] = True
        flagged_scenes.add(scene_id)

    total_scenes = ego_motion_df.scene_id.nunique()
    summary = {
        "total_scenes": total_scenes,
        "flagged_scenes": len(flagged_scenes),
        "clean_scenes": total_scenes - len(flagged_scenes),
        "flagged_scene_ids": sorted(flagged_scenes),
        "issue_totals": {
            "timestamp_monotonicity_violations": sum(r.get("timestamp_monotonicity_violations", 0) for r in report.values()),
            "duplicate_camera_frames": sum(r.get("duplicate_camera_frames", 0) for r in report.values()),
            "scenes_with_ego_pose_gaps": sum(1 for r in report.values() if r.get("ego_pose_gap_count", 0) > 0),
            "scenes_with_sync_issues": len(sync_issues),
        },
    }
    return {"summary": summary, "per_scene": report}


if __name__ == "__main__":
    from load_nuscenes import load_all
    ego_motion, ego_pose_kf, camera, meta = load_all(max_scenes=2)
    result = run_quality_checks(ego_motion, ego_pose_kf, camera)
    import json
    print(json.dumps(result["summary"], indent=2))
