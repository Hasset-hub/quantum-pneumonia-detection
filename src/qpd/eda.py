"""Checks on raw images, before augmentation or normalization."""
from collections import defaultdict
import hashlib

import numpy as np


def audit_images(splits, size=128):
    """Return integrity issues and exact-pixel duplicate groups across all splits.

    splits maps split names to (images, labels). Constant images are flagged for
    review, not declared corrupt. Hashes cannot establish patient-level separation
    or detect near duplicates, resized copies, or differently cropped images.
    """
    issues, hashes = [], defaultdict(list)
    for split, (images, labels) in splits.items():
        labels = np.asarray(labels).reshape(-1)
        if len(images) != len(labels):
            raise ValueError(f"{split}: image and label counts differ")
        for index, (image, label) in enumerate(zip(images, labels)):
            image = np.asarray(image)
            reasons = []
            if image.shape != (size, size):
                reasons.append("unexpected shape")
            if image.dtype != np.uint8:
                reasons.append("expected uint8 pixels")
            if not np.isfinite(image).all():
                reasons.append("non-finite pixels")
            if image.size and ((image < 0).any() or (image > 255).any()):
                reasons.append("pixels outside 0..255")
            if not image.size:
                reasons.append("empty image")
            elif image.min() == image.max():
                reasons.append("constant image: review")
            if label not in (0, 1):
                reasons.append("invalid label")
            record = {"split": split, "index": index,
                      "label": int(label) if label in (0, 1) else str(label)}
            if reasons:
                issues.append({**record, "issues": reasons})
            digest = hashlib.sha256()
            digest.update(str((image.shape, image.dtype.str)).encode())
            digest.update(image.tobytes())
            hashes[digest.hexdigest()].append(record)
    duplicates = [
        {"sha256": digest, "cross_split": len({r['split'] for r in rows}) > 1,
         "conflicting_labels": len({r['label'] for r in rows}) > 1,
         "members": rows}
        for digest, rows in hashes.items() if len(rows) > 1
    ]
    return {"images_checked": sum(len(x) for x, _ in splits.values()),
            "issues": issues, "duplicate_groups": duplicates}
