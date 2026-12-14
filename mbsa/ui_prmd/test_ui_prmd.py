"""Small protocol checks for the secondary dataset adapter."""

from mbsa.ui_prmd.anatomy import KINECT_JOINTS, VICON_ANGLES, VICON_MARKERS, label


def test_joint_order_widths():
    assert len(VICON_ANGLES) == len(VICON_MARKERS) == 39
    assert len(KINECT_JOINTS) == 22
    assert label("vicon_angles_group_17_velocity_rms") == "Vicon angle: Left knee · velocity rms"
    assert label("kinect_positions_group_19_range90") == "Kinect position: Right lower leg · range90"


def test_frozen_protocol():
    from mbsa.ui_prmd.run_benchmark import CFG
    assert CFG["outer"] == "leave_one_subject_out"
    assert CFG["inner_folds"] == 3
    assert CFG["ridge_alpha"] == [1.0, 10.0, 100.0]
