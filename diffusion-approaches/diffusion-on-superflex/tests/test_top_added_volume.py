import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import top_added_volume as T  # noqa: E402


def assembly(scales, centres, exps=(1.0, 1.0), exist=None):
    P = len(scales)
    return {"scale": torch.tensor(scales)[None].float(), "shape": torch.tensor(exps).float().expand(1, P, 2).clone(),
            "rotate": torch.eye(3).expand(1, P, 3, 3).clone(), "trans": torch.tensor(centres)[None].float(),
            "exist": torch.tensor(exist or [1.0] * P).reshape(1, P, 1), "tapering": torch.zeros(1, P, 2),
            "bending_k": torch.zeros(1, P, 3), "bending_a": torch.zeros(1, P, 3)}


def test_union_volume_of_spheres():
    r, d = 0.2, 0.2
    ball = 4 / 3 * math.pi * r ** 3
    union = 2 * ball - math.pi * (4 * r + d) * (2 * r - d) ** 2 / 12
    one = assembly([[r] * 3, [r] * 3], [[0, 0, 0], [d, 0, 0]], exist=[1.0, 0.0])        # second one inactive
    two = assembly([[r] * 3, [r] * 3], [[0, 0, 0], [d, 0, 0]])
    v = T.volume_change(one, two, resolution=128)
    assert v["V_before"] == pytest.approx(ball, rel=0.01)
    assert v["V_after"][0] == pytest.approx(union, rel=0.01)                           # overlap counted once
    assert v["gross"][0] == pytest.approx(union - ball, rel=0.02) and v["removed"][0] == 0
    assert v["net"][0] == pytest.approx(v["gross"][0] - v["removed"][0])
    back = T.volume_change(two, one, resolution=128)
    assert back["gross"][0] == 0 and back["removed"][0] == pytest.approx(v["gross"][0], rel=0.02)


def test_box_and_empty():
    box = assembly([[0.3, 0.05, 0.2]], [[0.1, -0.2, 0.0]], exps=(0.1, 0.1))
    none = assembly([[0.3, 0.05, 0.2]], [[0.1, -0.2, 0.0]], exist=[0.0])
    v = T.volume_change(none, box, resolution=128)
    assert v["V_before"] == 0
    assert v["V_after"][0] == pytest.approx(8 * 0.3 * 0.05 * 0.2, rel=0.04)    # exponent 0.1: slightly rounded box


def test_boxes_lose_nothing(work):
    """Culling to each primitive's mesh box gives the full-grid union, on tapered / bent pseudo-GT chairs."""
    import synth
    from flex_diffusion import eval_modules
    for i in range(3):
        p = {k: v.float() for k, v in synth.val_chair(i).items()}
        axes, h = T.make_grid([(p, 0)], 64)
        pts = torch.cartesian_prod(*[torch.as_tensor(a) for a in axes])
        sdf = eval_modules()["eval"].sdf_batch(pts[None], {k: v.double() for k, v in p.items()})[0]
        full = (sdf[p["exist"][0].reshape(-1) > 0.5] < 0).any(0)
        mine = T.occupancy(p, 0, axes, h).reshape(-1)
        assert int((full ^ mine).sum()) <= 0.001 * int(full.sum())


def test_spread_indices():
    assert T.spread_indices(3, 100) == [0, 1, 2]
    s = T.spread_indices(1000, 100)
    assert len(set(s)) == 100 and s[0] == 0 and s[-1] == 999


def test_end_to_end(work, tmp_path):
    chosen = T.main(["--ckpt", work["ckpt"], "--cache", work["cache"], "--top", "2", "--K", "3", "--seed", "5",
                     "--resolution", "48", "--device", "cpu", "--out_dir", str(tmp_path)])
    assert sorted(chosen["indices"]) == [0, 1] and chosen["seed"] == 5
    assert chosen["seeds"] == [5 + i for i in chosen["indices"]]
    assert json.loads((tmp_path / "top_indices.json").read_text()) == chosen
    objs = json.loads((tmp_path / "volumes.json").read_text())["objects"]
    assert [o["net"] for o in objs] == sorted((o["net"] for o in objs), reverse=True)
    for o in objs:
        assert o["net"] == pytest.approx(o["gross"] - o["removed"])
    assert (tmp_path / "volumes.csv").exists() and (tmp_path / "top_added_volume.png").stat().st_size > 0
