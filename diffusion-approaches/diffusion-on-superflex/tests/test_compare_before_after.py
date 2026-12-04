"""scripts/compare_before_after.py: end to end on a synthetic cache with the tiny checkpoint of conftest.py."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

import synth

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_before_after.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("compare_before_after", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cache5(work):
    return synth.write_cache(work["root"] / "val5.pt", 5)


def test_default_objects_outputs_and_eval_parity(script, work, cache5, tmp_path):
    from diffusion_on_superflex import run_eval
    out = script.main(["--ckpt", work["ckpt"], "--cache", cache5, "--out_dir", str(tmp_path), "--seed", "3",
                       "--t_star", "20", "--device", "cpu", "--dpi", "60"])
    assert out["settings"]["indices"] == [0, 1, 3, 4]
    for ext in ("png", "pdf", "csv", "json"):
        assert (tmp_path / f"before_after.{ext}").stat().st_size > 0
    with open(tmp_path / "before_after.csv") as f:
        assert len(list(csv.DictReader(f))) == 4 * 2 + 2

    ref = tmp_path / "eval.json"                       # eval.py itself with K=1 gives the 'after' numbers
    run_eval(["--ckpt", work["ckpt"], "--partial_cache", cache5, "--K", 1, "--seed", 3, "--max_objects", 2,
              "--sampler_args", '{"t_star": 20}', "--out", ref])
    for row, mine in zip(json.loads(ref.read_text())["per_object"], out["rows"]):   # objects 0 and 1
        after = mine["metrics"]["after"]
        assert after["iou"] == pytest.approx(row["A1_medoid_iou"], abs=1e-6)
        assert after["cd_l1"] == pytest.approx(row["A1_medoid_cd_l1"], abs=1e-6)
        assert after["ucd"] == pytest.approx(row["A2_ucd_mean"], abs=1e-6)


def test_from_json_seed_and_warnings(script, work, cache5, tmp_path, capsys):
    spec = tmp_path / "top_indices.json"
    spec.write_text(json.dumps({"indices": [4, 2], "seed": 5, "K": 3}))
    base = ["--ckpt", work["ckpt"], "--cache", cache5, "--t_star", "20", "--device", "cpu", "--dpi", "60"]
    a = script.main(base + ["--from_json", str(spec), "--out_dir", str(tmp_path / "a")])
    assert a["settings"]["indices"] == [4, 2] and [r["seed"] for r in a["rows"]] == [9, 7]
    assert "WARNING" in capsys.readouterr().out
    b = script.main(base + ["--indices", "4", "2", "4", "2", "--seed", "5", "--out_dir", str(tmp_path / "b")])
    assert [r["metrics"] for r in b["rows"][:2]] == [r["metrics"] for r in a["rows"]]    # reproducible
    with pytest.raises(SystemExit):
        script.main(base + ["--indices", "0", "1", "2", "9", "--out_dir", str(tmp_path / "c")])
