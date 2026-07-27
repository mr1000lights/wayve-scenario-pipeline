"""
Loads real nuScenes v1.0-mini metadata + CAN bus expansion data and builds
the same table shapes the rest of the pipeline (data_quality.py,
scenario_tagging.py, pipeline.py) expects: ego_motion, ego_pose_keyframe,
camera_frames, scenes_meta.

Only metadata/JSON tables are used - no camera images or LiDAR point clouds
are read, since the pipeline only operates on timestamps, ego-motion
signals, and frame metadata.

Data sources per scene:
- scene.json / sample.json / sample_data.json / calibrated_sensor.json /
  sensor.json  -> nuScenes v1.0-mini core metadata
- can_bus/<scene>_pose.json  -> 50 Hz ego-motion (position, orientation,
  acceleration, rotation_rate, velocity) - this IS the real GNSS/IMU-derived
  ego-motion signal referenced in the job description.
- ego_pose.json (nuScenes core) -> a second, independent pose stream
  (one entry per sample_data / lidar sweep) used as a cross-check source,
  analogous to comparing two positioning subsystems.
"""
import json
import os
import numpy as np
import pandas as pd

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
MINI_DIR = os.path.join(RAW_DIR, "v1.0-mini", "v1.0-mini")
CAN_BUS_DIR = os.path.join(RAW_DIR, "can_bus", "can_bus")


def load_table(name):
    with open(os.path.join(MINI_DIR, f"{name}.json")) as f:
        return pd.DataFrame(json.load(f))


def quat_to_yaw(w, x, y, z):
    """Standard quaternion (w,x,y,z) -> yaw (rotation about z) in radians."""
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def load_can_bus_message(scene_name, message):
    path = os.path.join(CAN_BUS_DIR, f"{scene_name}_{message}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def build_ego_motion(scene_name, t0_utime):
    """High-rate (50Hz) ego-motion from CAN bus 'pose' messages: this is the
    real GNSS/IMU-derived signal - position, orientation, acceleration,
    rotation_rate, velocity, all natively provided by the vehicle's
    localization + IMU stack."""
    messages = load_can_bus_message(scene_name, "pose")
    if not messages:
        return pd.DataFrame(columns=["scene_id", "timestamp", "x", "y", "yaw_rad", "speed_mps", "yaw_rate_rad_s", "ax", "ay"])

    rows = []
    for m in messages:
        w, x, y, z = m["orientation"]
        yaw = quat_to_yaw(w, x, y, z)
        vx, vy, vz = m["vel"]
        speed = float(np.linalg.norm([vx, vy, vz]))
        ax, ay, az = m["accel"]
        rrx, rry, rrz = m["rotation_rate"]
        rows.append({
            "scene_id": scene_name,
            "timestamp": (m["utime"] - t0_utime) / 1e6,
            "x": m["pos"][0], "y": m["pos"][1],
            "yaw_rad": yaw,
            "speed_mps": speed,
            "yaw_rate_rad_s": rrz,
            "ax": ax, "ay": ay,
        })
    return pd.DataFrame(rows)


def build_ego_pose_keyframe(scene_name, scene_sample_tokens, sample_data_df, ego_pose_df, calibrated_sensor_df, sensor_df, t0_utime):
    """Second, independent position stream: nuScenes' own ego_pose table,
    taken from the LIDAR_TOP sensor's sample_data records (dense, one per
    lidar sweep), scoped to this scene only. Used as a cross-check against
    the CAN bus pose stream, the same role 'gnss' played against
    'ego_motion' previously."""
    lidar_sensor_tokens = sensor_df[sensor_df.channel == "LIDAR_TOP"].token
    lidar_calib_tokens = calibrated_sensor_df[calibrated_sensor_df.sensor_token.isin(lidar_sensor_tokens)].token
    lidar_sd = sample_data_df[
        sample_data_df.calibrated_sensor_token.isin(lidar_calib_tokens)
        & sample_data_df.sample_token.isin(scene_sample_tokens)
    ]

    rows = []
    for _, sd in lidar_sd.iterrows():
        pose = ego_pose_df[ego_pose_df.token == sd.ego_pose_token]
        if pose.empty:
            continue
        pose = pose.iloc[0]
        rows.append({
            "scene_id": scene_name,
            "timestamp": (sd.timestamp - t0_utime) / 1e6,
            "x": pose.translation[0], "y": pose.translation[1],
        })
    return pd.DataFrame(rows)


def build_camera_frames(scene_name, scene_sample_tokens, sample_data_df, calibrated_sensor_df, sensor_df, t0_utime):
    camera_sensor_tokens = sensor_df[sensor_df.modality == "camera"].token
    camera_calib = calibrated_sensor_df[calibrated_sensor_df.sensor_token.isin(camera_sensor_tokens)]
    calib_to_channel = camera_calib.merge(sensor_df, left_on="sensor_token", right_on="token", suffixes=("", "_sensor"))
    calib_to_channel = dict(zip(calib_to_channel.token, calib_to_channel.channel))

    cam_sd = sample_data_df[
        sample_data_df.calibrated_sensor_token.isin(camera_calib.token)
        & sample_data_df.sample_token.isin(scene_sample_tokens)
    ]
    rows = []
    for _, sd in cam_sd.iterrows():
        rows.append({
            "scene_id": scene_name,
            "timestamp": (sd.timestamp - t0_utime) / 1e6,
            "frame_id": sd.token,
            "channel": calib_to_channel.get(sd.calibrated_sensor_token, "UNKNOWN"),
        })
    return pd.DataFrame(rows)


def load_all(max_scenes=None):
    """max_scenes: if set, only process the first N scenes - useful for
    quick local testing without processing the full mini split every time."""
    scene_df = load_table("scene")
    sample_df = load_table("sample")
    sample_data_df = load_table("sample_data")
    ego_pose_df = load_table("ego_pose")
    calibrated_sensor_df = load_table("calibrated_sensor")
    sensor_df = load_table("sensor")
    log_df = load_table("log")

    if max_scenes is not None:
        scene_df = scene_df.head(max_scenes)

    all_ego_motion, all_ego_pose_kf, all_camera, all_meta = [], [], [], []

    for _, scene in scene_df.iterrows():
        scene_name = scene["name"]
        scene_samples = sample_df[sample_df.scene_token == scene.token].sort_values("timestamp")
        if scene_samples.empty:
            continue
        scene_sample_tokens = set(scene_samples.token)
        t0_utime = scene_samples.timestamp.min()
        t_last = scene_samples.timestamp.max()

        ego_motion = build_ego_motion(scene_name, t0_utime)
        ego_pose_kf = build_ego_pose_keyframe(scene_name, scene_sample_tokens, sample_data_df, ego_pose_df, calibrated_sensor_df, sensor_df, t0_utime)
        camera_frames = build_camera_frames(scene_name, scene_sample_tokens, sample_data_df, calibrated_sensor_df, sensor_df, t0_utime)

        log_row = log_df[log_df.token == scene.log_token]
        location = log_row.iloc[0].location if not log_row.empty else "unknown"

        all_ego_motion.append(ego_motion)
        all_ego_pose_kf.append(ego_pose_kf)
        all_camera.append(camera_frames)
        all_meta.append({
            "scene_id": scene_name,
            "description": scene.description,
            "location": location,
            "duration_s": (t_last - t0_utime) / 1e6,
            "n_samples": int(scene.nbr_samples),
        })

    ego_motion_all = pd.concat(all_ego_motion, ignore_index=True) if all_ego_motion else pd.DataFrame()
    ego_pose_kf_all = pd.concat(all_ego_pose_kf, ignore_index=True) if all_ego_pose_kf else pd.DataFrame()
    camera_all = pd.concat(all_camera, ignore_index=True) if all_camera else pd.DataFrame()
    meta_all = pd.DataFrame(all_meta)

    return ego_motion_all, ego_pose_kf_all, camera_all, meta_all


if __name__ == "__main__":
    ego_motion, ego_pose_kf, camera, meta = load_all(max_scenes=2)
    print(f"Scenes loaded (sample): {len(meta)}")
    print(meta[["scene_id", "location", "duration_s", "n_samples"]])
    print()
    print(f"ego_motion (CAN bus 50Hz pose) rows: {len(ego_motion)}")
    print(f"ego_pose_keyframe (LIDAR-linked) rows: {len(ego_pose_kf)}")
    print(f"camera_frames rows: {len(camera)}")
