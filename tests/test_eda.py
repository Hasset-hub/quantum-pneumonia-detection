import numpy as np
import pytest

from qpd.eda import audit_images


def test_audit_finds_within_and_cross_split_duplicates_and_label_conflicts():
    a = np.arange(4, dtype=np.uint8).reshape(2, 2)
    b = a + 10
    report = audit_images({
        "train": (np.array([a, a, b]), np.array([0, 0, 1])),
        "test": (np.array([b]), np.array([0])),
    }, size=2)
    assert report["images_checked"] == 4
    assert report["issues"] == []
    groups = report["duplicate_groups"]
    assert len(groups) == 2
    cross = [g for g in groups if g["cross_split"]]
    assert len(cross) == 1 and cross[0]["conflicting_labels"]
    assert {r["split"] for r in cross[0]["members"]} == {"train", "test"}


def test_audit_flags_bad_pixels_shape_labels_and_constant_images():
    images = [np.array([[np.nan, 300.0]]), np.zeros((2, 2), dtype=np.uint8)]
    report = audit_images({"train": (images, [7, 0])}, size=2)
    assert "non-finite pixels" in report["issues"][0]["issues"]
    assert "unexpected shape" in report["issues"][0]["issues"]
    assert "invalid label" in report["issues"][0]["issues"]
    assert "pixels outside 0..255" in report["issues"][0]["issues"]
    assert "constant image: review" in report["issues"][1]["issues"]


def test_audit_rejects_mismatched_counts():
    with pytest.raises(ValueError, match="counts differ"):
        audit_images({"train": (np.zeros((2, 2, 2)), [0])}, size=2)
