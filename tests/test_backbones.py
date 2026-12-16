"""Frozen ImageNet vs finetuned backbone: separate embedding files, correct weight source, different features.

No ImageNet download and no GPU: `build_backbone` is stubbed or called with pretrained=False.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

import qpd.train as train
from qpd.models import build_backbone


def _cfg(backbone: str, artifacts="artifacts"):
    return OmegaConf.create({"backbone": backbone, "paths": {"artifacts": str(artifacts)}})


def _random_backbone(seed: int):
    torch.manual_seed(seed)
    return build_backbone(pretrained=False).eval()


def test_embeddings_path_differs_per_backbone():
    assert train._embeddings_path(_cfg("finetuned")) == Path("artifacts/embeddings.npz")
    assert train._embeddings_path(_cfg("imagenet")) == Path("artifacts/embeddings_imagenet.npz")


def test_embeddings_path_rejects_unknown_backbone():
    with pytest.raises(ValueError):
        train._embeddings_path(_cfg("resnet50"))


def test_finetuned_loads_backbone_pt(tmp_path):
    saved = _random_backbone(seed=0).state_dict()
    torch.save(saved, tmp_path / "backbone.pt")
    loaded = train._load_backbone(_cfg("finetuned", tmp_path)).state_dict()
    assert saved.keys() == loaded.keys()
    assert all(torch.equal(saved[k], loaded[k]) for k in saved)


def test_imagenet_uses_pretrained_weights_not_backbone_pt(tmp_path, monkeypatch):
    calls = []

    def fake_build_backbone(pretrained=True):
        calls.append(pretrained)
        return torch.nn.Identity()

    monkeypatch.setattr(train, "build_backbone", fake_build_backbone)
    # tmp_path has no backbone.pt: reading it would raise FileNotFoundError.
    train._load_backbone(_cfg("imagenet", tmp_path))
    assert calls == [True]


@torch.no_grad()
def test_frozen_and_finetuned_embeddings_differ():
    x = torch.randn(2, 3, 128, 128)
    imagenet_like, finetuned_like = _random_backbone(seed=1), _random_backbone(seed=2)
    a, b = imagenet_like(x), finetuned_like(x)
    assert a.shape == b.shape == (2, 512)
    assert not torch.allclose(a, b)
