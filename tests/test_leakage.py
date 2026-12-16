"""No train/test leakage: the official splits are disjoint and subsampling only touches training indices.

The dataset is read from $QPD_DATA_ROOT (default: data). If it cannot be downloaded (no network), the
dataset tests are skipped locally. CI caches data/ and always runs them.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pytest

from qpd.data import stratified_fraction

DATA_ROOT = os.environ.get("QPD_DATA_ROOT", "data")
SPLITS = ("train", "val", "test")
OFFICIAL_SIZES = {"train": 4708, "val": 524, "test": 624}
SWEEP_FRACS = (0.01, 0.05, 0.25, 1.0)  # data_frac values used in `make sweep-data`
SEEDS = (0, 1, 2)


@pytest.fixture(scope="module")
def raw_splits():
    """Raw uint8 images and labels per split (no transforms)."""
    medmnist = pytest.importorskip("medmnist")
    os.makedirs(DATA_ROOT, exist_ok=True)
    out = {}
    for split in SPLITS:
        try:
            ds = medmnist.PneumoniaMNIST(split=split, root=DATA_ROOT, size=128, download=True)
        except Exception as e:  # noqa: BLE001 - network / download errors vary by platform
            reason = f"PneumoniaMNIST (size=128) not available in {DATA_ROOT!r} and could not be downloaded: {e}"
            if os.environ.get("CI"):  # never silently skip the leakage check in GitHub Actions
                pytest.fail(reason)
            pytest.skip(reason)
        out[split] = (ds.imgs, ds.labels.ravel())
    return out


@pytest.fixture(scope="module")
def split_hashes(raw_splits):
    return {s: [hashlib.sha1(img.tobytes()).hexdigest() for img in imgs] for s, (imgs, _) in raw_splits.items()}


def test_official_split_sizes(raw_splits):
    sizes = {s: len(imgs) for s, (imgs, _) in raw_splits.items()}
    assert sizes == OFFICIAL_SIZES


def _overlap(split_hashes, a: str, b: str) -> int:
    return len(set(split_hashes[a]) & set(split_hashes[b]))


@pytest.mark.parametrize("a,b", [("train", "test"), ("val", "test")])
def test_no_image_shared_with_test(split_hashes, a, b):
    n = _overlap(split_hashes, a, b)
    assert n == 0, f"{n} identical images found in both {a} and {b}"


# Known PneumoniaMNIST duplicate issue: 8 identical images appear in both train and val (all label 1;
# val rows 61, 105, 172, 236, 244, 253, 302, 473). Val is only used for checkpoint selection, so this
# makes best_val_auroc slightly optimistic but does not affect test metrics. Assert the exact count so
# any new train/val leakage still fails.
KNOWN_TRAIN_VAL_DUPLICATES = 8


def test_train_val_overlap_is_only_the_known_duplicates(split_hashes):
    n = _overlap(split_hashes, "train", "val")
    assert n == KNOWN_TRAIN_VAL_DUPLICATES, (
        f"{n} identical images found in both train and val (expected the {KNOWN_TRAIN_VAL_DUPLICATES} known duplicates)"
    )


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("frac", SWEEP_FRACS)
def test_subsampling_only_uses_training_indices(raw_splits, frac, seed):
    train_labels = raw_splits["train"][1]
    idx = stratified_fraction(train_labels, frac, seed)
    assert len(idx) == len(np.unique(idx)), "duplicate indices in subsample"
    assert idx.min() >= 0 and idx.max() < len(train_labels), "index outside the training split"
    assert set(train_labels[idx]) == {0, 1}, "subsample lost a class"
