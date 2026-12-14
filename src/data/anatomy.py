"""Named UMONS anatomical anchors for cross-sensor diagnostics.

Qualisys locations are skin markers, while Kinect locations are estimated
joint centers. Correspondences are approximate and never treated as identical
bone positions. Marker placements follow Tits et al., Data in Brief (2018).
"""
import numpy as np

KINECT_JOINTS = (
    "SpineBase", "SpineMid", "Neck", "Head", "ShoulderLeft", "ElbowLeft",
    "WristLeft", "HandLeft", "ShoulderRight", "ElbowRight", "WristRight",
    "HandRight", "HipLeft", "KneeLeft", "AnkleLeft", "FootLeft",
    "HipRight", "KneeRight", "AnkleRight", "FootRight", "SpineShoulder",
    "HandTipLeft", "ThumbLeft", "HandTipRight", "ThumbRight")

KINECT_ANCHORS = {
    "pelvis": (0,), "head": (3,),
    "shoulder_l": (4,), "shoulder_r": (8,),
    "wrist_l": (6,), "wrist_r": (10,),
    "hip_l": (12,), "hip_r": (16,),
    "knee_l": (13,), "knee_r": (17,),
    "ankle_l": (14,), "ankle_r": (18,),
    "foot_l": (15,), "foot_r": (19,),
}

QUALISYS_ANCHORS = {
    "pelvis": ("L_IAS", "L_IPS", "R_IAS", "R_IPS"),
    "head": ("LFHD", "LBHD", "RFHD", "RBHD"),
    "shoulder_l": ("LAC",), "shoulder_r": ("RAC",),
    "wrist_l": ("L_RSP", "L_USP"), "wrist_r": ("R_RSP", "R_USP"),
    "hip_l": ("L_IAS", "L_IPS"), "hip_r": ("R_IAS", "R_IPS"),
    "knee_l": ("L_FLE", "L_FME"), "knee_r": ("R_FLE", "R_FME"),
    "ankle_l": ("L_FAL", "L_TAM"), "ankle_r": ("R_FAL", "R_TAM"),
    "foot_l": ("L_FM1", "L_FM2", "L_FM5"),
    "foot_r": ("R_FM1", "R_FM2", "R_FM5"),
}


def anchors(pose):
    coords = pose["coords"]
    valid = pose["joint_valid"]
    if pose["sensor_id"] == "kinect":
        groups = KINECT_ANCHORS
    elif pose["sensor_id"] == "qualisys":
        names = {name: i for i, name in enumerate(pose["joint_names"])}
        missing = {name for group in QUALISYS_ANCHORS.values() for name in group if name not in names}
        if missing:
            raise ValueError(f"Missing anatomical markers: {sorted(missing)}")
        groups = {key: tuple(names[name] for name in group)
                  for key, group in QUALISYS_ANCHORS.items()}
    else:
        raise ValueError("Unknown sensor")
    result = {}
    for key, indexes in groups.items():
        subset = coords[:, indexes]
        mask = valid[:, indexes]
        count = mask.sum(1)
        position = (subset * mask[..., None]).sum(1) / np.maximum(count[:, None], 1)
        result[key] = (position, count == len(indexes))
    return result


def frame_anatomy(landmarks, frame):
    def vector(a, b):
        return landmarks[a][0][frame] - landmarks[b][0][frame]
    return {"vertical": vector("head", "pelvis"),
            "lateral": vector("shoulder_l", "shoulder_r"),
            "torso_length": float(np.linalg.norm(vector("head", "pelvis"))),
            "shoulder_width": float(np.linalg.norm(vector("shoulder_l", "shoulder_r")))}
