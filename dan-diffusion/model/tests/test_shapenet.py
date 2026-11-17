"""ShapeNet (Occupancy-Networks layout) access and partial-view preparation, on a tiny fake tree."""
import json
import os

import numpy as np
import pytest

from model.data.shapenet import category_id, load_cloud, read_split, select_subset, write_mirror
from run.prepare_shapenet import make_partials

CID = "03001627"


@pytest.fixture()
def tree(tmp_path):
    rng = np.random.default_rng(0)
    root = tmp_path / "ShapeNet"
    ids = {"train": [f"tr{i}" for i in range(8)], "val": ["va0", "va1"], "test": ["te0", "te1", "te2"]}
    for split, lst in ids.items():
        (root / CID).mkdir(parents=True, exist_ok=True)
        # one listed id has no data on disk and must be ignored
        (root / CID / f"{split}.lst").write_text("\n".join(lst + (["ghost"] if split == "train" else [])) + "\n")
        for m in lst:
            d = root / CID / m
            d.mkdir()
            p = rng.normal(size=(3000, 3))
            p = p / np.linalg.norm(p, axis=1, keepdims=True) * np.array([0.4, 0.3, 0.2])  # ellipsoid shell
            np.savez(d / "pointcloud.npz", points=p.astype(np.float16), normals=p.astype(np.float16),
                     loc=np.zeros(3), scale=np.array(1.0))
    return str(root), ids


def test_category_and_split(tree):
    root, ids = tree
    assert category_id("chair") == CID == category_id(CID)
    with pytest.raises(ValueError):
        category_id("spaceship")
    assert read_split(root, "chair", "train") == ids["train"]   # 'ghost' dropped
    assert read_split(root, CID, "test") == ids["test"]


def test_subset_is_deterministic_and_official(tree):
    root, ids = tree
    a = select_subset(root, "chair", {"train": 4, "val": None, "test": 2}, seed=3)
    b = select_subset(root, "chair", {"train": 4, "val": None, "test": 2}, seed=3)
    c = select_subset(root, "chair", {"train": 4, "val": None, "test": 2}, seed=4)
    assert a == b and a != c
    assert len(a["train"]) == 4 and len(a["test"]) == 2 and a["val"] == ids["val"]
    assert set(a["train"]) <= set(ids["train"]) and not set(a["train"]) & set(a["test"])


def test_load_cloud(tree):
    root, ids = tree
    p = load_cloud(root, "chair", ids["train"][0])
    assert p.dtype == np.float32 and p.shape == (3000, 3)
    q = load_cloud(root, "chair", ids["train"][0], 500, np.random.default_rng(0))
    assert q.shape == (500, 3)


def test_mirror(tree, tmp_path):
    root, ids = tree
    sub = select_subset(root, "chair", {"train": 3, "val": 1, "test": 2}, seed=0)
    cdir = write_mirror(root, str(tmp_path / "mirror"), "chair", sub)
    for split, lst in sub.items():
        assert open(os.path.join(cdir, f"{split}.lst")).read().split() == lst
        for m in lst:   # links resolve to the original data, nothing is copied
            assert os.path.islink(os.path.join(cdir, m))
            assert os.path.isfile(os.path.join(cdir, m, "pointcloud.npz"))
    write_mirror(root, str(tmp_path / "mirror"), "chair", sub)   # idempotent


def test_partials(tree):
    root, ids = tree
    data, frac = make_partials(root, "chair", ids["test"], seed=0, n_partial=256, n_gt=512, min_visible=50)
    assert data["partials"].shape == (3,) and data["partials"][0].shape == (256, 3)
    assert data["gt"].shape == (3, 512, 3) and data["cameras"].shape == (3, 3)
    assert list(data["names"]) == ids["test"] and 0.05 < frac < 0.9
    for p, g, cam in zip(data["partials"], data["gt"], data["cameras"]):
        ctr = (g.min(0) + g.max(0)) / 2
        v = (cam - ctr) / np.linalg.norm(cam - ctr)
        assert (p.mean(0) - g.mean(0)) @ v > 0   # the visible part is on the camera side
        assert np.abs(p).max() <= np.abs(g).max() + 0.01
    again, _ = make_partials(root, "chair", ids["test"], seed=0, n_partial=256, n_gt=512, min_visible=50)
    assert np.allclose(again["gt"], data["gt"])
