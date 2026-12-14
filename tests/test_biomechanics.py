import numpy as np
from src.features.biomechanics import extract_pose_features


def test_constant_pelvis_speed_is_physical_mps():
    time = np.arange(6) * .1
    x = np.zeros((6, 25, 3))
    x[:, :, 0] = 2 * time[:, None]
    x[:, 3, 2] = 1
    x[:, 4, 1], x[:, 8, 1] = .2, -.2
    pose = {"coords": x, "frame_timestamps": time,
            "joint_valid": np.ones((6, 25), bool), "sensor_id": "kinect"}
    feature = extract_pose_features(pose)
    assert np.isclose(feature["pelvis_speed_mps_median"], 2)
    assert np.isclose(feature["shoulder_width_m_median"], .4)
