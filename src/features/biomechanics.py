"""Fixed, label-independent UMONS movement and recording-quality features."""
import numpy as np
from src.data.anatomy import anchors


def _summary(values, prefix):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {prefix + "_median": np.nan, prefix + "_p90": np.nan,
                prefix + "_iqr": np.nan}
    return {prefix + "_median": float(np.median(values)),
            prefix + "_p90": float(np.quantile(values, .9)),
            prefix + "_iqr": float(np.quantile(values, .75) - np.quantile(values, .25))}


def _angle(a, b, c):
    left = a - b
    right = c - b
    denominator = np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1)
    cosine = np.sum(left * right, axis=-1) / np.maximum(denominator, 1e-8)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def extract_pose_features(pose):
    """Return interpretable kinematics; no practitioner label is read."""
    points = anchors(pose)
    time = np.asarray(pose["frame_timestamps"], dtype=float)
    dt = np.diff(time)
    if len(dt) < 2 or np.any(dt <= 0):
        raise ValueError("Invalid physical timebase")
    result = {"duration_s": float(time[-1] - time[0]),
              "frame_count": len(time),
              "joint_valid_fraction": float(pose["joint_valid"].mean()),
              "median_frame_interval_s": float(np.median(dt)),
              "gap_fraction_over_1p5x": float(np.mean(dt > 1.5 * np.median(dt)))}
    def position(name):
        return points[name][0]
    def valid(name):
        return points[name][1]
    for name, a, b in (("torso_length_m", "head", "pelvis"),
                       ("shoulder_width_m", "shoulder_l", "shoulder_r"),
                       ("hip_width_m", "hip_l", "hip_r"),
                       ("stance_width_m", "ankle_l", "ankle_r")):
        distance = np.linalg.norm(position(a) - position(b), axis=-1)
        result.update(_summary(distance[valid(a) & valid(b)], name))
    for name in ("pelvis", "wrist_l", "wrist_r", "ankle_l", "ankle_r"):
        location = position(name)
        good = valid(name)[1:] & valid(name)[:-1]
        speed = np.linalg.norm(np.diff(location, axis=0), axis=-1) / dt
        result.update(_summary(speed[good], name + "_speed_mps"))
        result[name + "_path_length_m"] = float(np.sum(speed[good] * dt[good]))
        result[name + "_speed_spike_fraction"] = float(np.mean(speed[good] > 2.0)) if good.any() else np.nan
    for side in ("l", "r"):
        shoulder, wrist, hip, knee, ankle = [position(f"{part}_{side}") for part in
                                             ("shoulder", "wrist", "hip", "knee", "ankle")]
        # Qualisys elbow is represented by the midpoint of medial and lateral
        # epicondyles; Kinect elbow is its estimated joint center.
        if pose["sensor_id"] == "kinect":
            elbow = pose["coords"][:, 5 if side == "l" else 9]
            elbow_valid = pose["joint_valid"][:, 5 if side == "l" else 9]
        else:
            names = {n: i for i, n in enumerate(pose["joint_names"])}
            indexes = [names[f"{side.upper()}_HLE"], names[f"{side.upper()}_HME"]]
            elbow = pose["coords"][:, indexes].mean(1)
            elbow_valid = pose["joint_valid"][:, indexes].all(1)
        elbow_good = valid(f"shoulder_{side}") & elbow_valid & valid(f"wrist_{side}")
        knee_good = valid(f"hip_{side}") & valid(f"knee_{side}") & valid(f"ankle_{side}")
        result.update(_summary(_angle(shoulder, elbow, wrist)[elbow_good],
                               f"elbow_{side}_angle_deg"))
        result.update(_summary(_angle(hip, knee, ankle)[knee_good],
                               f"knee_{side}_angle_deg"))
        wrist_extent = np.linalg.norm(wrist - shoulder, axis=-1)
        result.update(_summary(wrist_extent[valid(f"wrist_{side}") & valid(f"shoulder_{side}")],
                               f"wrist_{side}_reach_m"))
    left = result["wrist_l_speed_mps_median"]
    right = result["wrist_r_speed_mps_median"]
    result["wrist_speed_asymmetry"] = abs(left - right) / max(left + right, 1e-6)
    return result
