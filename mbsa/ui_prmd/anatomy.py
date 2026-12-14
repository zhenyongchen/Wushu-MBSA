"""UI-PRMD channel order from Vakanski et al. (2018), Table 2."""

VICON_ANGLES = (
    "Head absolute", "Left head", "Right head", "Left neck", "Right neck",
    "Left clavicle", "Right clavicle", "Thorax absolute", "Left thorax", "Right thorax",
    "Pelvis absolute", "Left pelvis", "Right pelvis", "Left hip", "Right hip",
    "Left femur", "Right femur", "Left knee", "Right knee", "Left tibia", "Right tibia",
    "Left ankle", "Right ankle", "Left foot", "Right foot", "Left toe", "Right toe",
    "Left shoulder", "Right shoulder", "Left elbow", "Right elbow", "Left radius",
    "Right radius", "Left wrist", "Right wrist", "Left upper hand", "Right upper hand",
    "Left hand", "Right hand",
)

KINECT_JOINTS = (
    "Waist absolute", "Spine", "Chest", "Neck", "Head", "Head tip",
    "Left collar", "Left upper arm", "Left forearm", "Left hand",
    "Right collar", "Right upper arm", "Right forearm", "Right hand",
    "Left upper leg", "Left lower leg", "Left foot", "Left toes",
    "Right upper leg", "Right lower leg", "Right foot", "Right toes",
)

VICON_MARKERS = (
    "Left head front", "Right head front", "Left back head", "Right back head",
    "C7", "T10", "Clavicle", "Sternum", "Right back", "Left shoulder", "Left upper arm",
    "Left elbow", "Left forearm", "Left wrist A", "Left wrist B", "Left finger",
    "Right shoulder", "Right upper arm", "Right elbow", "Right forearm", "Right wrist A",
    "Right wrist B", "Right finger", "Left ASIS", "Right ASIS", "Left PSIS", "Right PSIS",
    "Left thigh", "Left knee", "Left tibia", "Left ankle", "Left heel", "Left toe",
    "Right thigh", "Right knee", "Right tibia", "Right ankle", "Right heel", "Right toe",
)


def label(feature: str) -> str:
    for prefix, names, source in (("vicon_angles_group_", VICON_ANGLES, "Vicon angle"),
                                  ("vicon_positions_group_", VICON_MARKERS, "Vicon position"),
                                  ("kinect_angles_group_", KINECT_JOINTS, "Kinect angle"),
                                  ("kinect_positions_group_", KINECT_JOINTS, "Kinect position")):
        if feature.startswith(prefix):
            index = int(feature[len(prefix):len(prefix)+2])
            suffix = feature[len(prefix)+3:]
            return f"{source}: {names[index]} · {suffix.replace('_', ' ')}"
    return feature.replace("_", " ")
