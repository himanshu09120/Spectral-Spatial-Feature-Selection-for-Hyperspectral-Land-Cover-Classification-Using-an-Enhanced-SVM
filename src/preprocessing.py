"""Partition generation and auditable training-only preprocessing."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def assert_disjoint(*partitions):
    combined = np.concatenate(partitions)
    if np.unique(combined).size != combined.size:
        raise ValueError("Leakage: partitions overlap or contain repeated indices")


def assert_spatial_separation(shape, partitions, window):
    """Check actual square feature supports, including diagonal neighbours."""
    occupied = np.zeros(shape, dtype=bool)
    for indices in partitions:
        mask = np.zeros(shape, dtype=bool)
        mask.ravel()[indices] = True
        footprint = binary_dilation(mask, structure=np.ones((window, window), dtype=bool))
        if np.any(occupied & footprint):
            raise ValueError("Leakage: spatial feature footprints overlap across partitions")
        occupied |= footprint


def spatial_partitions(labels, config, seed):
    """First coverage-feasible block permutation; never inspect spectra or scores.

    Labels are used only for stratification/coverage. Failed assignments are
    rejected before any training. Seeds and block geometry are never changed.
    """
    settings = config["spatial_block"]
    size, buffer = settings["block_size"], settings["buffer"]
    radius = config["spatial_window"] // 2
    if type(size) is not int or size <= 2 * buffer:
        raise ValueError("Block size must be an integer greater than twice the buffer")
    if type(buffer) is not int or buffer < max(1, radius):
        raise ValueError("Block buffer per partition must be >= max(1, window radius)")
    attempts = settings.get("max_assignment_attempts", 1)
    minimum = settings.get("min_class_pixels", 1)
    if type(attempts) is not int or attempts < 1 or type(minimum) is not int or minimum < 1:
        raise ValueError("Assignment attempts and minimum class pixels must be positive integers")
    rows, cols = np.indices(labels.shape)
    blocks = rows // size * ((labels.shape[1] + size - 1) // size) + cols // size
    ids = np.unique(blocks)
    ntrain = int(len(ids) * config["split"]["train"])
    nval = int(len(ids) * config["split"]["validation"])
    if min(ntrain, nval, len(ids) - ntrain - nval) < 1:
        raise ValueError("Too few blocks for three nonempty partitions")
    rng = np.random.default_rng(seed)
    classes = np.unique(labels[labels > 0])
    for attempt in range(1, attempts + 1):
        shuffled = rng.permutation(ids)
        groups = np.split(shuffled, [ntrain, ntrain + nval])
        partitions = []
        for group in groups:
            # Square erosion is essential: default cross erosion misses corners.
            mask = binary_erosion(np.isin(blocks, group),
                                  structure=np.ones((3, 3), dtype=bool),
                                  iterations=buffer, border_value=0)
            partitions.append(np.flatnonzero(mask.ravel() & (labels.ravel() > 0)))
        if all(all(np.count_nonzero(labels.ravel()[p] == c) >= minimum for c in classes)
               for p in partitions):
            assert_spatial_separation(labels.shape, partitions, config["spatial_window"])
            return partitions, {"assignment_attempt": attempt, "block_size": size,
                "buffer_per_partition": buffer, "min_class_pixels": minimum,
                "block_ids": [g.tolist() for g in groups],
                "excluded_labelled_pixels": int(np.count_nonzero(labels) - sum(map(len, partitions))),
                "footprints_disjoint": True}
    raise ValueError(f"spatial_block seed {seed}: no all-class assignment in {attempts} attempts "
                     f"with >= {minimum} pixels per class per partition; do not drop classes silently")


def make_split(labels, config, seed, protocol="spatial_block"):
    flat = labels.ravel()
    labelled = np.flatnonzero(flat > 0)
    fractions = config["split"]
    if protocol == "pixel":
        train_pool, rest = train_test_split(labelled, train_size=fractions["train"],
                                            stratify=flat[labelled], random_state=seed)
        validation, test = train_test_split(rest, test_size=fractions["test"] / (1 - fractions["train"]),
                                            stratify=flat[rest], random_state=seed)
    elif protocol == "spatial_block":
        (train_pool, validation, test), _ = spatial_partitions(labels, config, seed)
    else:
        raise ValueError(f"Unknown protocol {protocol}")
    assert_disjoint(train_pool, validation, test)
    classes = np.unique(flat[labelled])
    for name, indices in [("train", train_pool), ("validation", validation), ("test", test)]:
        if not np.array_equal(np.unique(flat[indices]), classes):
            raise ValueError(f"{protocol} split seed {seed}: {name} lacks classes; choose block design before evaluation")
    # One shared capped subset is used by all methods. Discarded training pixels never enter evaluation.
    rng = np.random.default_rng(seed)
    train = np.concatenate([rng.choice(train_pool[flat[train_pool] == c],
                                       min(config["train_cap_per_class"], np.sum(flat[train_pool] == c)),
                                       replace=False) for c in classes])
    rng.shuffle(train)
    assert_disjoint(train, validation, test)
    return {"train": train, "train_pool": train_pool, "validation": validation, "test": test}


def training_scaler(features, train_indices):
    """Only the explicitly supplied training rows can determine fitted statistics."""
    scaler = StandardScaler()
    scaler.fit(features[train_indices])
    return scaler


def training_noise_pairs(cube, train_indices, max_pairs=20000, seed=0, min_pairs=10):
    """Horizontal/vertical one-step differences, both endpoints in capped training set.

    Cov((x_p-x_q)/sqrt(2)) estimates noise under independent equal-covariance
    neighbour noise and locally constant signal. Signal edges can bias it upward.
    """
    mask = np.zeros(cube.shape[:2], dtype=bool)
    mask.ravel()[train_indices] = True
    grid = np.arange(mask.size).reshape(mask.shape)
    hp = mask[:, :-1] & mask[:, 1:]
    vp = mask[:-1, :] & mask[1:, :]
    first = np.concatenate([grid[:, :-1][hp], grid[:-1, :][vp]])
    second = np.concatenate([grid[:, 1:][hp], grid[1:, :][vp]])
    if len(first) < min_pairs:
        raise ValueError(f"MNF needs >= {min_pairs} training-only neighbour pairs; found {len(first)}. Increase training cap or predeclare a lower pair minimum.")
    keep = np.random.default_rng(seed).choice(len(first), min(len(first), max_pairs), replace=False)
    pairs = np.column_stack([first[keep], second[keep]])
    if not np.isin(pairs, train_indices).all():
        raise AssertionError("Noise pair includes a non-training pixel")
    return pairs
