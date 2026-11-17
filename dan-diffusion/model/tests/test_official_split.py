"""build_tokens with the official ShapeNet splits (separate train / val / test prediction files)."""
import numpy as np

from model.data.build_tokens import build
from model.data.io import params_to_handler_arrays
from model.data.synthetic import generate_params


def _write(path, n, seed, prefix):
    p = generate_params(n, 16, seed=seed)
    names = [f"{prefix}{i}" for i in range(n)]
    np.savez_compressed(path, **params_to_handler_arrays(p, names, np.zeros((n, 1, 3), np.float32)))


def test_official_split(tmp_path):
    tr, va, te = (str(tmp_path / f"{s}.npz") for s in ("tr", "va", "te"))
    _write(tr, 40, 0, "tr"); _write(va, 6, 1, "va"); _write(te, 8, 2, "te")
    out = str(tmp_path / "tokens.npz")
    build([f"chair={tr}"], out, K=16, exist_threshold=0.5, val_frac=0.0, test_frac=0.0, seed=0, min_prims=1,
          min_std=0.1, val_specs=[f"chair={va}"], test_specs=[f"chair={te}"])
    d = np.load(out, allow_pickle=True)
    names = d["names"]
    assert d["tokens"].shape[0] == len(names) == 54
    for key, prefix in (("train", "tr"), ("val", "va"), ("test", "te")):
        assert all(str(names[i]).startswith(prefix) for i in d[key]), key
    assert len(d["train"]) == 40 and len(d["val"]) == 6 and len(d["test"]) == 8
    assert list(d["class_names"]) == ["chair"] and set(d["classes"]) == {0}


def test_random_split_unchanged(tmp_path):
    tr = str(tmp_path / "tr.npz"); _write(tr, 30, 0, "o")
    out = str(tmp_path / "tokens.npz")
    build([f"chair={tr}"], out, K=16, exist_threshold=0.5, val_frac=0.1, test_frac=0.2, seed=0, min_prims=1, min_std=0.1)
    d = np.load(out, allow_pickle=True)
    assert len(d["val"]) == 3 and len(d["test"]) == 6 and len(d["train"]) == 21
