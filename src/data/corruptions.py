"""Reproducible artificial sensor degradation on copied subject bags."""
import torch


def corrupt_one_sensor(batch, seed, mask_fraction=.2, noise_std_m=.025, force_sensor=None):
    device = batch["kinect"].device
    generator = torch.Generator(device=device).manual_seed(seed)
    result = {key: value.clone() if torch.is_tensor(value) else value for key, value in batch.items()}
    reps = batch["valid_repetitions"]
    b, g, r = reps.shape
    damaged_sensor = (torch.randint(0, 2, (b, g, r), generator=generator, device=device)
                      if force_sensor is None else torch.full((b, g, r), force_sensor, device=device))
    for index, pose_key, mask_key in ((0, "kinect", "joint_valid_k"),
                                       (1, "qualisys", "joint_valid_q")):
        selected = (damaged_sensor == index) & reps
        pose = result[pose_key]
        valid = result[mask_key]
        new_missing = (torch.rand(valid.shape, generator=generator, device=device) < mask_fraction)
        new_missing &= selected[..., None, None]
        valid &= ~new_missing
        noise = torch.randn(pose.shape, generator=generator, device=device) * noise_std_m
        pose += noise * selected[..., None, None, None]
        pose.masked_fill_(~valid[..., None], 0)
    return result, damaged_sensor
