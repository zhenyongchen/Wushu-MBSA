"""Feature-level synthetic-damage reliability, fit without skill ratings."""
import numpy as np

EXCLUDE = ("duration_s", "frame_count", "median_frame_interval_s",
           "joint_valid_fraction", "gap_fraction_over_1p5x", "spike_fraction")


def comparable_keys(columns):
    k = {name[3:] for name in columns if name.startswith("k__")}
    q = {name[3:] for name in columns if name.startswith("q__")}
    return sorted(name for name in k & q if not any(term in name for term in EXCLUDE))


def _safe(values, medians):
    return np.where(np.isfinite(values), values, medians)


class FeatureReliability:
    def __init__(self, ridge=10.):
        self.ridge = ridge

    def fit(self, clean, corrupted, train_subjects, keys):
        """Fit on sampled outer/inner training practitioners only."""
        self.keys = keys
        train = clean.loc[clean.participant_id.isin(train_subjects)].copy()
        if set(train.participant_id) != set(train_subjects):
            raise ValueError("Missing reliability-training practitioner")
        self.medians = {}
        self.scales = {}
        for sensor, prefix in (("kinect", "k__"), ("qualisys", "q__")):
            values = train[[prefix + name for name in keys]].to_numpy(dtype=float)
            median = np.nanmedian(values, axis=0)
            median[~np.isfinite(median)] = 0
            filled = _safe(values, median)
            scale = np.nanmedian(np.abs(filled - median), axis=0) * 1.4826
            scale = np.maximum(scale, .01)
            self.medians[sensor], self.scales[sensor] = median, scale
        # Bound label-free reliability fitting cost with a deterministic
        # first-three-per-gesture training sample. Skill fitting still uses all.
        chosen = train.sort_values("sample_id").groupby(
            ["participant_id", "gesture_id"], sort=True).head(3)
        clean_by_id = clean.set_index("sample_id")
        corrupted = corrupted.loc[corrupted.sample_id.isin(chosen.sample_id)]
        designs, targets = [], []
        for sensor in ("kinect", "qualisys"):
            own, other = self._pair(clean_by_id.loc[chosen.sample_id], sensor)
            design = self._design(clean_by_id.loc[chosen.sample_id], sensor, own, other,
                                  clean_by_id.loc[chosen.sample_id], "clean")
            designs.append(design)
            targets.append(np.ones(own.shape))
            damage_rows = corrupted.loc[corrupted.sensor == sensor]
            base = clean_by_id.loc[damage_rows.sample_id]
            own_clean, other = self._pair(base, sensor)
            own_damaged = self._normalize(
                damage_rows[["f__" + name for name in keys]].to_numpy(dtype=float), sensor)
            design = self._design(base, sensor, own_damaged, other, damage_rows, "damaged")
            designs.append(design)
            targets.append(np.exp(-np.abs(own_damaged - own_clean)))
        x = np.concatenate(designs, axis=0)
        y = np.concatenate(targets, axis=0)
        # Independent ridge regression for each anatomical feature. Batched
        # normal equations avoid 50+ Python estimator objects per fold.
        xtx = np.einsum("nfd,nfe->fde", x, x, optimize=True)
        xty = np.einsum("nfd,nf->fd", x, y, optimize=True)
        penalty = np.eye(x.shape[-1]) * self.ridge
        penalty[0, 0] = 0
        self.coefficients = np.linalg.solve(xtx + penalty[None], xty[..., None])[..., 0]
        self.training_subjects = tuple(sorted(train_subjects))
        return self

    def _normalize(self, values, sensor):
        return (_safe(values, self.medians[sensor]) - self.medians[sensor]) / self.scales[sensor]

    def _pair(self, rows, sensor):
        prefix = "k__" if sensor == "kinect" else "q__"
        opposite = "q__" if sensor == "kinect" else "k__"
        other_sensor = "qualisys" if sensor == "kinect" else "kinect"
        own = self._normalize(rows[[prefix + name for name in self.keys]].to_numpy(dtype=float), sensor)
        other = self._normalize(rows[[opposite + name for name in self.keys]].to_numpy(dtype=float), other_sensor)
        return own, other

    def _design(self, base, sensor, own, other, own_rows, mode):
        n, f = own.shape
        prefix = "k__" if mode == "clean" and sensor == "kinect" else \
                 "q__" if mode == "clean" else "f__"
        def column(name, default):
            key = prefix + name
            return own_rows[key].fillna(default).to_numpy(dtype=float) if key in own_rows else np.full(n, default)
        quality = [column("joint_valid_fraction", 0),
                   column("gap_fraction_over_1p5x", 1),
                   column("pelvis_speed_spike_fraction", 1)]
        pair_corr = base.pair_correlation.fillna(0).to_numpy(dtype=float)
        duration_diff = base.pair_duration_difference_s.fillna(.2).to_numpy(dtype=float)
        scalar = lambda value: np.broadcast_to(value[:, None], (n, f))
        return np.stack([np.ones((n, f)), np.full((n, f), float(sensor == "kinect")),
                         np.abs(own), np.abs(other), np.abs(own - other),
                         scalar(quality[0]), scalar(quality[1]), scalar(quality[2]),
                         scalar(pair_corr), scalar(duration_diff)], axis=-1)

    def weights(self, rows):
        result = {}
        for sensor in ("kinect", "qualisys"):
            own, other = self._pair(rows, sensor)
            x = self._design(rows, sensor, own, other, rows, "clean")
            result[sensor] = np.clip(np.einsum("nfd,fd->nf", x, self.coefficients), .05, 1.)
        return result

    def fuse(self, rows):
        k, _ = self._pair(rows, "kinect")
        q, _ = self._pair(rows, "qualisys")
        weights = self.weights(rows)
        return (weights["kinect"] * k + weights["qualisys"] * q) / (
            weights["kinect"] + weights["qualisys"])
